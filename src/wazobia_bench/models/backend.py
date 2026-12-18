ARCH_REGISTRY: dict[tuple[str, str], type] = {}

def register_arch(backend: str, arch: str):
    def wrapper(cls):
        ARCH_REGISTRY[(backend, arch)] = cls
        return cls
    return wrapper