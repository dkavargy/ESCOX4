"""One-time setup: embed the three taxonomies and link the Lightcast AI skills to ESCO and O*NET.

    python -m escox4.build [--config config.yaml]

Run it once. The index is saved in the work folder and reused by every later extraction.
"""
import sys

from . import s2_embed, s3_align


def main():
    args = sys.argv[1:]
    for step in (s2_embed, s3_align):
        sys.argv = [step.__name__] + args
        step.main()


if __name__ == "__main__":
    main()
