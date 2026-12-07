def sample_indices(frame_count: int, limit: int = 32) -> list[int]:
    count = min(frame_count, limit)
    if count <= 1:
        return [0] if count == 1 else []
    return [round(i * (frame_count - 1) / (count - 1)) for i in range(count)]
