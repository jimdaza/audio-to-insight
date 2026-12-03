# shellcheck shell=bash
# =============================================================================
#  config/services.yaml, read from the shell (make setup asks for keys before
#  any Python environment exists). The same file the pipeline reads
#  (src/audio_to_insight/services.py, which also checks it); this reads only
#  the simple "field: value" lines of each service, and
#  tests/test_services.py keeps the two readings equal.
#
#    svc_names [TYPE]        the services, in the file's order (openai, ollama)
#    svc_field NAME FIELD    one field of one service, without quotes or comment
# =============================================================================

A2I_SERVICES_FILE="${A2I_SERVICES_FILE:-config/services.yaml}"

svc_names() {
  awk -v want="${1:-}" '
    /^services:/ { inside = 1; next }
    inside && /^[^ #]/ { inside = 0 }
    inside && /^  [a-z][a-z0-9-]*:[[:space:]]*$/ {
      name = $1; sub(":", "", name); order[++n] = name; next
    }
    inside && n && /^    type:/ { t = $2; types[order[n]] = t }
    END { for (i = 1; i <= n; i++) if (want == "" || types[order[i]] == want) print order[i] }
  ' "$A2I_SERVICES_FILE"
}

svc_field() {
  awk -v name="$1" -v field="$2" '
    /^services:/ { inside = 1; next }
    inside && /^[^ #]/ { inside = 0 }
    inside && /^  [a-z][a-z0-9-]*:[[:space:]]*$/ { current = ($1 == name ":"); next }
    inside && current && index($0, "    " field ":") == 1 {
      value = substr($0, length(field) + 6)
      sub(/^[[:space:]]+/, "", value)
      sub(/[[:space:]]+#.*$/, "", value)
      gsub(/^"|"$/, "", value)
      print value
      exit
    }
  ' "$A2I_SERVICES_FILE"
}
