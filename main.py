"""Top-level CLI entrypoint for the MESI Artifact Cache Coherence Engine."""

from __future__ import annotations

import sys

from mesi_token_coherence.cli import main

if __name__ == "__main__":
    sys.exit(main())
