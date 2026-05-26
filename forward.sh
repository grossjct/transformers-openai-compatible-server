#!/bin/bash
# forward.sh — forward the transformer-server to localhost via a socat relay pod
# Usage: ./forward.sh [-n namespace] [-l label-selector] [-p local-port]

NAMESPACE="jgp2"
LOCAL_PORT="8000"
POD_PORT="8080"
RELAY_LISTEN_PORT="9090"
RELAY_POD_NAME="transformer-relay"
LABEL_SELECTOR=""
POD_NAME_PREFIX="workload"

while getopts "n:l:p:h" opt; do
  case $opt in
    n) NAMESPACE="$OPTARG" ;;
    l) LABEL_SELECTOR="$OPTARG" ;;
    p) LOCAL_PORT="$OPTARG" ;;
    h)
      echo "Usage: $0 [-n namespace] [-l label-selector] [-p local-port]"
      echo ""
      echo "  -n  Kubernetes namespace          (default: jgp)"
      echo "  -l  Label selector to find pod    (e.g. app=transformer-server)"
      echo "  -p  Local port to forward to      (default: 8000)"
      exit 0
      ;;
    *) echo "Usage: $0 [-n namespace] [-l label-selector] [-p local-port]" >&2; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Find the transformer-server pod
# ---------------------------------------------------------------------------

find_pod() {
  if [[ -n "$LABEL_SELECTOR" ]]; then
    kubectl get pods -n "$NAMESPACE" --no-headers \
      -l "$LABEL_SELECTOR" \
      -o custom-columns=":metadata.name" \
      | grep -v '^$' | head -1
  else
    kubectl get pods -n "$NAMESPACE" --no-headers \
      -o custom-columns=":metadata.name" \
      | grep "^${POD_NAME_PREFIX}" | head -1
  fi
}

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

cleanup() {
  echo ""
  echo "Cleaning up..."
  kill "$PORT_FORWARD_PID" 2>/dev/null
  wait "$PORT_FORWARD_PID" 2>/dev/null
  kubectl delete pod "$RELAY_POD_NAME" -n "$NAMESPACE" --ignore-not-found
}

trap cleanup INT TERM EXIT

# ---------------------------------------------------------------------------
# Kill any stale process already on LOCAL_PORT
# ---------------------------------------------------------------------------

fuser -k "${LOCAL_PORT}/tcp" 2>/dev/null || true

# ---------------------------------------------------------------------------
# Locate pod and get its IP
# ---------------------------------------------------------------------------

pod=$(find_pod)

if [[ -z "$pod" ]]; then
  if [[ -n "$LABEL_SELECTOR" ]]; then
    echo "Error: no pod found in namespace '$NAMESPACE' matching label '$LABEL_SELECTOR'" >&2
  else
    echo "Error: no pod found in namespace '$NAMESPACE' with name starting with '$POD_NAME_PREFIX'" >&2
    echo "Tip: pass -l <label-selector> to target a specific pod (e.g. -l app=transformer-server)" >&2
  fi
  exit 1
fi

echo "Found pod: $pod"

pod_ip=$(kubectl get pod "$pod" -n "$NAMESPACE" -o jsonpath='{.status.podIP}')
echo "Pod IP: $pod_ip"

# ---------------------------------------------------------------------------
# Delete any leftover relay pod from a previous run
# ---------------------------------------------------------------------------

kubectl delete pod "$RELAY_POD_NAME" -n "$NAMESPACE" --ignore-not-found

# ---------------------------------------------------------------------------
# Create the socat relay pod
# ---------------------------------------------------------------------------

kubectl run "$RELAY_POD_NAME" \
  -n "$NAMESPACE" \
  --image=alpine/socat \
  --restart=Never \
  --command -- socat \
    "TCP-LISTEN:${RELAY_LISTEN_PORT},fork,reuseaddr" \
    "TCP:${pod_ip}:${POD_PORT}"

echo "Waiting for relay pod to start..."
kubectl wait --for=condition=Ready "pod/$RELAY_POD_NAME" -n "$NAMESPACE" --timeout=120s

# ---------------------------------------------------------------------------
# Port-forward the relay pod to localhost
# ---------------------------------------------------------------------------

kubectl port-forward "pod/$RELAY_POD_NAME" "${LOCAL_PORT}:${RELAY_LISTEN_PORT}" -n "$NAMESPACE" \
  > /tmp/transformer-forward.log 2>&1 &
PORT_FORWARD_PID=$!

sleep 1

if ! kill -0 "$PORT_FORWARD_PID" 2>/dev/null; then
  echo "Error: port-forward failed to start. Check /tmp/transformer-forward.log" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Print usage hints
# ---------------------------------------------------------------------------

echo ""
echo "Transformer server forwarded → http://localhost:${LOCAL_PORT}"
echo ""
echo "Quick smoke-test:"
echo "  curl http://localhost:${LOCAL_PORT}/v1/models"
echo ""
echo "Chat example:"
cat <<EOF
  curl http://localhost:${LOCAL_PORT}/v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
EOF
echo ""
echo "OpenAI SDK base_url: http://localhost:${LOCAL_PORT}/v1"
echo ""
echo "Press [ENTER] or Ctrl+C to stop..."
read -r

cleanup
