#!/bin/sh
# Render the compose stack's agentgateway configuration (plan 2.3) to stdout:
#
#   render-config.sh <config.yaml> <mcp-policies.yaml> <control-ip> <session-key> <llm-models.yaml> <llm-policies.yaml> <guard-ip> <memory-ip>
#
# - @CONTROL_IP@ becomes the address the MCP and LLM listeners bind to (plan 2.5);
# - @GUARD_IP@ becomes the address the decisions listener binds to, the
#   gateway's on the guard network (plan 6.4);
# - @MEMORY_IP@ becomes the address the memory-decisions listener binds to,
#   the gateway's on the memory network (plan 5.6);
# - @SESSION_KEY@ becomes the session key (review queue, spikes S1 and S2, item 9);
# - the line holding "# @MCP_POLICIES@" becomes the domain's compiled policy
#   (infra/agentgateway/policy/<domain>/mcp-policies.yaml, decision record
#   0014), indented under mcp.policies, without its comment lines;
# - the line holding "# @LLM_MODELS@" becomes the LLM listener's models
#   (infra/agentgateway/models/<upstream>.yaml: mock, or live for the live
#   smoke test of plan 2.6), indented under llm, without its comment lines;
# - the line holding "# @LLM_POLICIES@" becomes the domain's compiled LLM
#   policy (infra/agentgateway/policy/<domain>/llm-policies.yaml, plan 3.3),
#   indented under llm.policies, without its comment lines.
#
# The init service runs it on every `up` (infra/compose/init.sh), and
# infra/tests/test_gateway_config.py checks its output. POSIX sh and awk only:
# init runs it in a slim Python image, and the test runs it on the host.
set -eu

template=${1:?usage: render-config.sh <config.yaml> <mcp-policies.yaml> <control-ip> <session-key> <llm-models.yaml> <llm-policies.yaml> <guard-ip> <memory-ip>}
policies=${2:?the compiled policy file}
ip=${3:?the gateway control address}
key=${4:?the session key}
models=${5:?the models file of the LLM listener}
llm_policies=${6:?the compiled LLM policy file}
guard_ip=${7:?the gateway guard-network address}
memory_ip=${8:?the gateway memory-network address}

for address in "$ip" "$guard_ip" "$memory_ip"; do
  case $address in
    *[!0-9.]* | "") echo "render-config: not an IPv4 address: $address" >&2; exit 1 ;;
  esac
done
[ "$ip" != "$guard_ip" ] && [ "$ip" != "$memory_ip" ] && [ "$guard_ip" != "$memory_ip" ] || {
  echo "render-config: the control, guard and memory addresses must differ" >&2; exit 1
}
case $key in
  *[!0-9a-f]* | "") echo "render-config: the session key must be hex" >&2; exit 1 ;;
esac
[ -f "$policies" ] || { echo "render-config: no compiled policy at $policies" >&2; exit 1; }
[ -f "$models" ] || { echo "render-config: no models file at $models" >&2; exit 1; }
[ -f "$llm_policies" ] || { echo "render-config: no compiled LLM policy at $llm_policies" >&2; exit 1; }
for marker in MCP_POLICIES LLM_MODELS LLM_POLICIES; do
  grep -q "# @$marker@" "$template" || {
    echo "render-config: $template has no @$marker@ line" >&2; exit 1
  }
done

awk -v policies="$policies" -v models="$models" -v llm_policies="$llm_policies" -v ip="$ip" -v guard_ip="$guard_ip" -v memory_ip="$memory_ip" -v key="$key" '
  function insert(file, marker,    indent, line) {
    indent = marker; sub(/#.*/, "", indent)
    while ((getline line < file) > 0) {
      if (line ~ /^[ \t]*#/ || line ~ /^[ \t]*$/) continue
      print indent line
    }
    close(file)
  }
  /# @MCP_POLICIES@/ { insert(policies, $0); next }
  /# @LLM_MODELS@/ { insert(models, $0); next }
  /# @LLM_POLICIES@/ { insert(llm_policies, $0); next }
  { gsub(/@CONTROL_IP@/, ip); gsub(/@GUARD_IP@/, guard_ip); gsub(/@MEMORY_IP@/, memory_ip); gsub(/@SESSION_KEY@/, key); print }
' "$template"
