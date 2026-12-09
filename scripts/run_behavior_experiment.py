"""Run five-fold training on one dataset."""
import sys

from phishing_chain.cli import main

if __name__ == "__main__":
    main(["cv", *sys.argv[1:]])
