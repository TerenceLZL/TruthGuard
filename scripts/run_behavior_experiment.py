"""Run the five-fold matched-budget augmentation comparison on one dataset."""
import sys

from phishing_chain.cli import main
from phishing_chain.behavior_augmentation import ARMS

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--arms" not in args:
        args = [*args, "--arms", *ARMS]
    main(["cv", *args])
