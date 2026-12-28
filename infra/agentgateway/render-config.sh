#!/bin/sh
# Render the compose stack's agentgateway configuration (plan 2.3) to stdout:
#
#   render-config.sh <config.yaml> <mcp-policies.yaml> <control-ip> <session-key>
#
# - @CONTROL_IP@ becomes the address the listeners bind to (plan 2.5);
# - @SESSION_KEY@ becomes the session key (review queue, spikes S1 and S2, item 9);
# - the line holding "# @MCP_POLICIES@" becomes the domain's compiled policy
#   (infra/agentgateway/policy/<domain>/mcp-policies.yaml, decision record
#   0014), indented under mcp.policies, without its comment lines.
#
# The init service runs it on every `up` (infra/compose/init.sh), and
# infra/tests/test_gateway_config.py checks its output. POSIX sh and awk only:
# init runs it in a slim Python image, and the test runs it on the host.
set -eu

template=${1:?usage: render-config.sh <config.yaml> <mcp-policies.yaml> <control-ip> <session-key>}
policies=${2:?the compiled policy file}
ip=${3:?the gateway control address}
key=${4:?the session key}

case $ip in
  *[!0-9.]* | "") echo "render-config: not an IPv4 address: $ip" >&2; exit 1 ;;
esac
case $key in
  *[!0-9a-f]* | "") echo "render-config: the session key must be hex" >&2; exit 1 ;;
esac
[ -f "$policies" ] || { echo "render-config: no compiled policy at $policies" >&2; exit 1; }
grep -q '# @MCP_POLICIES@' "$template" || {
  echo "render-config: $template has no @MCP_POLICIES@ line" >&2; exit 1
}

awk -v policies="$policies" -v ip="$ip" -v key="$key" '
  /# @MCP_POLICIES@/ {
    indent = $0; sub(/#.*/, "", indent)
    while ((getline line < policies) > 0) {
      if (line ~ /^[ \t]*#/ || line ~ /^[ \t]*$/) continue
      print indent line
    }
    close(policies)
    next
  }
  { gsub(/@CONTROL_IP@/, ip); gsub(/@SESSION_KEY@/, key); print }
' "$template"
