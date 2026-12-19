# WHAT: Marks the engine folder as a Python package so `from engine.media import probe` works.
# WHY:  The engine is the video-making pipeline. It lives next to the API (app/) but does
#       not depend on it, so we can run and test it from the command line on its own.
# HOW:  It stays empty on purpose.
