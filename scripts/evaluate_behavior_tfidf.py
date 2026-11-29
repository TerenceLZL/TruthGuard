"""Train the five-fold TF-IDF comparator."""
import sys

from phishing_chain.cli import main

if __name__ == "__main__":
    main(["tfidf", *sys.argv[1:]])
