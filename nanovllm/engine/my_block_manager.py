from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence

class Block:
    def __init__(self, block_id):
        self.id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_block_ids = deque(range(num_blocks))
        self.used_block_ids = set()
        self.hash_to_block_id : dict[int, int] = {}

    def can_allocate(self, seq) -> int:
        prefix = -1
        is_cached_count = 0
        is_used_count = 0
        for i in range(seq.num_blocks -1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, prefix)
            block_id = self.hash_to_block_id.get(h,-1)
            if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
                prefix = h
                is_cached_count += 1
                if block_id in self.used_block_ids:
                    is_used_count += 1
            else:
                break
        num_needuse_blocks = seq.num_blocks - is_used_count
        return is_cached_count if num_needuse_blocks <= len(self.free_block_ids) else -1


    def allocate(self, seq, num_cached_blocks):
        prefix = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, prefix)
            block_id = self.hash_to_block_id.get(h,-1)
            if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
                prefix = h
                seq.block_table.append(block_id)
                if block_id in self.used_block_ids:
                    self.blocks[block_id].ref_count += 1
                else:
                    self.free_block_ids.remove(block_id)
                    self.used_block_ids.add(block_id)
                    self.blocks[block_id].ref_count = 1
        for _ in range(num_cached_blocks, seq.num_blocks):
            block_id = self.free_block_ids.popleft()
            block = self.blocks[block_id]
            if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
                del self.hash_to_block_id[block.hash]
            block.hash = -1
            block.token_ids = []
            self.used_block_ids.add(block_id)
            self.blocks[block_id].ref_count = 1
            seq.block_table.append(block_id)
        seq.num_cached_tokens = num_cached_blocks * self.block_size
    
    def deallocate(self, seq):
        for block_id in seq.block_table:
            self.blocks[block_id].ref_count -= 1
            if self.blocks[block_id].ref_count == 0: 
                self.used_block_ids.remove(block_id)   # 从 used 里删掉这个值
                self.free_block_ids.append(block_id)   # 加到 free 末尾
        seq.block_table.clear()
        seq.num_cached_tokens = 0

    def hash_blocks(self, seq):
        start = seq.num_cached_tokens //self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        for i in range(start, end):
            block_id = seq.block_table[i]
            block = self.blocks[block_id]
            token_ids = seq.block(i)
            hash_result = self.compute_hash(token_ids, self.blocks[seq.block_table[i-1]].hash if i > 0 else -1)
            block.hash = hash_result
            block.token_ids = token_ids
            self.hash_to_block_id[hash_result] = block_id
            

    def can_append(self, seq) -> bool :
        return not(seq.last_block_num_tokens == 1 and len(self.free_block_ids) < 1)

    def may_append(self, seq):
        if seq.last_block_num_tokens != 1 : 
            return 
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.hash = -1
        block.token_ids = []
        self.used_block_ids.add(block_id)
        self.blocks[block_id].ref_count = 1
        seq.block_table.append(block_id)

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()
