#!/usr/bin/env bash
# Compare the upstream agent-view fixtures with the shared copy in this repo and print a
# Markdown report of the JSON files added, removed or changed upstream.
#
# Usage: scripts/fixture-drift.sh <upstream-dir> <copy-dir>
#   e.g. scripts/fixture-drift.sh upstream/tests/fixtures/agent_view tests/fixtures/shared/agent_view
#
# It only compares the files byte for byte; it never runs or parses them. Drift is reported, not
# treated as an error: the exit status is 0 whatever the comparison finds, and 2 only for a
# usage error. Porting a change is a deliberate manual step that updates the copy and SOURCE.
#
# A missing <upstream-dir> counts as an empty one: a sparse checkout that matches no JSON file
# creates no directory, which means upstream removed or moved every fixture. The caller checks
# that the fetch itself succeeded. A missing <copy-dir> is a usage error.
set -uo pipefail
shopt -s nullglob

if [[ $# -ne 2 || ( -e "$1" && ! -d "$1" ) || ! -d "$2" ]]; then
  echo "usage: $0 <upstream-dir> <copy-dir>" >&2
  exit 2
fi

upstream_dir="$1"
copy_dir="$2"

# The sorted *.json file names in a directory, one per line.
json_names() {
  local path
  for path in "$1"/*.json; do
    [[ -f "$path" ]] && printf '%s\n' "${path##*/}"
  done | LC_ALL=C sort
}

added=()
removed=()
changed=()

while IFS= read -r name; do
  if [[ ! -f "$copy_dir/$name" ]]; then
    added+=("$name")
  elif ! cmp -s "$upstream_dir/$name" "$copy_dir/$name"; then
    changed+=("$name")
  fi
done < <(json_names "$upstream_dir")

while IFS= read -r name; do
  [[ -f "$upstream_dir/$name" ]] || removed+=("$name")
done < <(json_names "$copy_dir")

print_list() {
  local heading="$1"
  shift
  [[ $# -eq 0 ]] && return
  printf '\n### %s\n\n' "$heading"
  local name
  for name in "$@"; do
    printf -- '- `%s`\n' "$name"
  done
}

echo "## Fixture drift"
echo
if [[ ${#added[@]} -eq 0 && ${#removed[@]} -eq 0 && ${#changed[@]} -eq 0 ]]; then
  echo "No drift: the shared copy matches the upstream fixtures."
  exit 0
fi

echo "Drift found: the upstream fixtures differ from the shared copy. Port the change by hand"
echo "and update \`SOURCE\`."
# The ${a[@]+...} form expands an empty array to nothing under `set -u` in bash 3.2 too.
print_list "Added upstream" ${added[@]+"${added[@]}"}
print_list "Removed upstream" ${removed[@]+"${removed[@]}"}
print_list "Changed" ${changed[@]+"${changed[@]}"}
exit 0
