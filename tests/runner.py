import pytest


def main():
    raise SystemExit(pytest.main(["-v", "tests/"]))


if __name__ == "__main__":
    main()