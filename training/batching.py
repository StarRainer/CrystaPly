"""Shared offline scheduling controls. Importing this module needs only Python."""


def add_options(parser):
    parser.add_argument("--backend", choices=("cpu", "batch-cpu"), default="cpu")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="maximum leaves evaluated together"
    )
    parser.add_argument(
        "--active-roots",
        type=int,
        default=128,
        help="concurrent independent searches per worker",
    )
    parser.add_argument(
        "--tree-mib",
        type=int,
        default=512,
        help="total memory allowance for active search trees",
    )
    parser.add_argument(
        "--wait-us",
        type=int,
        default=2000,
        help="maximum time assembling a batch after its first leaf",
    )


def limits(args, workers):
    if not (
        1 <= args.batch_size <= 512
        and 1 <= args.active_roots <= 4096
        and args.tree_mib >= workers > 0
        and 0 <= args.wait_us <= 1_000_000
    ):
        raise ValueError("Invalid batch size, active roots, memory allowance or wait")
    return [
        str(n)
        for n in (
            args.batch_size,
            args.active_roots,
            args.tree_mib // workers,
            args.wait_us,
        )
    ]
