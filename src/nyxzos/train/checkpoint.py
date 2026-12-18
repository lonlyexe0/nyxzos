"""İSKELET — train görevi dolduracak."""


def save_checkpoint(root, model, optimizer, state):
    raise NotImplementedError("train görevi")


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    raise NotImplementedError("train görevi")


def latest_checkpoint(root):
    raise NotImplementedError("train görevi")
