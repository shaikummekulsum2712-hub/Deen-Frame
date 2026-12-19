# WHAT: Marks the tests folder as a package so pytest can import `app` correctly.
# WHY:  Without it, pytest may not find the `app` package when run from backend/.
# HOW:  It stays empty on purpose.
