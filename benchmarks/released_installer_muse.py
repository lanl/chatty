"""Run the Muse panels with the amended deployment checks used by the matrix."""

from released_installer_matrix import main as run_matrix


def main() -> None:
    run_matrix(muse_only=True)


if __name__ == "__main__":
    main()
