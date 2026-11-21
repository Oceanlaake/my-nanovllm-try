from collections import deque

from nanovllm.engine.sequence import Sequence

class Block:
    def __init__(self, block_id):
        self.id = block_id
        self.ref_count = 0

class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_block_ids = deque(range(num_blocks))
        self.used_block_ids = []

    def can_allocate(self, req) -> int:
        if req.num_blocks > len(self.free_block_ids):
            return -1
        return 0

    def allocate(self, req, num_cached_blocks):
        taken = req.num_blocks - num_cached_blocks;
        for _ in range(taken):
            block_id = self.free_block_ids.popleft()
            self.blocks[block_id].ref_count += 1
            self.used_block_ids.append(block_id)
            req.block_table.append(block_id)
    
    def deallocate(self, req):
        for block_id in req.block_table:
            self.used_block_ids.remove(block_id)   # 从 used 里删掉这个值
            self.free_block_ids.append(block_id)   # 加到 free 末尾
            self.blocks[block_id].ref_count = 0
        req.block_table.clear()
        req.num_cached_tokens = 0

    def hash_blocks(self, seq):
        pass
