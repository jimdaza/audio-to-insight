#!/bin/sh
# Build steps only (vm/Dockerfile): a network that intercepts TLS (a company
# proxy) needs its certificate. scripts/vm.sh passes settings/ca.crt, when
# there is one, as the build secret "ca": it is added to Debian's own
# certificates for this one step's downloads and never stored in the image.
set -eu
if [ -s /run/secrets/ca ]; then
  bundle="$(mktemp)"
  trap 'rm -f "$bundle"' EXIT
  cat /etc/ssl/certs/ca-certificates.crt /run/secrets/ca > "$bundle"
  export SSL_CERT_FILE="$bundle" CURL_CA_BUNDLE="$bundle" REQUESTS_CA_BUNDLE="$bundle"
fi
"$@"
