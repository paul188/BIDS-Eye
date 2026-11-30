"""Our exception classes and how the API answers them.

The backend defines an exception class only for a failure that is not a bug:
the database is down, the user is not signed in, a search expired. Each one
is defined next to the code that raises it, and callers catch it by name.
A bug shows up as one of Python's own exceptions (KeyError, TypeError, ...)
and is not caught.

Our classes derive from Exception, never from ValueError, KeyError and the
like, so an ``except ValueError`` meant for something else cannot swallow
them (tests/test_exception_bases.py).

domain.py    DomainError: the failures the client is told about
handlers.py  turns those, and any other exception, into a response
"""
