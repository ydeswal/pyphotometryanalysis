"""The app's version. One line per release is kept in CHANGELOG.csv at the top of the repository.

Change both values together with a new CHANGELOG.csv line whenever a release is published.
"""
APP_VERSION = "2.2.0"
APP_UPDATED = "2026-12-11"


def label():
    """'v2.0.0 · updated Dec 10, 2026' for the small line at the bottom of the page and sidebar."""
    import datetime
    try:
        d = datetime.date.fromisoformat(APP_UPDATED)
        when = f"{d.strftime('%b')} {d.day}, {d.year}"
    except ValueError:
        when = APP_UPDATED
    return f"v{APP_VERSION} · updated {when}"
