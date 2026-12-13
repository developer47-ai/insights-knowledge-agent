"""Knowledge agent for the insights team."""

# Use the operating system's certificate store for HTTPS. On machines where antivirus
# software inspects HTTPS (it re-signs connections with its own root certificate, which
# the OS trusts but Python's bundled list does not), requests would otherwise fail.
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:  # noqa: BLE001 - fall back to Python's default certificates
    pass
