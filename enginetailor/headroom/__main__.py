"""python -m enginetailor.headroom: the same CLI as python -m enginetailor headroom."""
import sys

from .cli import main

sys.exit(main())
