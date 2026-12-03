#!/usr/bin/env bash
# One-time setup script for Kind (3-node cluster) + Argo CD on Rocky Linux VM
# Run as the docker user (or a user with Docker permissions) on l00204932-node1.
set -euo pipefail

CLUSTER_NAME="insurance-mlops-cluster"
mkdir -p "$HOME/.local/bin"
export PATH="$HOME/.local/bin:$PATH"

install_bin() {
  local src="$1"
  local name="$2"
  chmod +x "$src"
  if sudo -n true 2>/dev/null; then
    sudo mv "$src" "/usr/local/bin/${name}"
  else
    mv "$src" "$HOME/.local/bin/${name}"
  fi
}

echo "[1/5] Checking kind and kubectl..."
if ! command -v kind >/dev/null 2>&1; then
  curl -Lo ./kind https://kind.sigs.k8s.io/dl/v0.31.0/kind-linux-amd64
  install_bin ./kind kind
fi

if ! command -v kubectl >/dev/null 2>&1; then
  curl -LO "https://dl.k8s.io/release/$(curl -Ls https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
  install_bin ./kubectl kubectl
fi

echo "[2/5] Creating 3-node Kind cluster (${CLUSTER_NAME})..."
if ! kind get clusters | grep -qx "${CLUSTER_NAME}"; then
  kind create cluster --name "${CLUSTER_NAME}" --config cluster/kind-config.yaml
fi
kubectl config use-context "kind-${CLUSTER_NAME}"
kubectl get nodes -o wide

echo "[3/5] Creating argocd, testing, and production namespaces..."
kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
kubectl create namespace testing --dry-run=client -o yaml | kubectl apply -f -
kubectl create namespace production --dry-run=client -o yaml | kubectl apply -f -

echo "[4/5] Installing Argo CD into argocd namespace..."
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml --server-side
echo "Waiting for Argo CD core components (server, repo-server, controller) to become ready..."
kubectl rollout status deployment/argocd-server -n argocd --timeout=240s
kubectl rollout status deployment/argocd-repo-server -n argocd --timeout=240s
kubectl rollout status statefulset/argocd-application-controller -n argocd --timeout=240s

echo "[5/5] Applying multi-environment Argo CD Applications (testing + production)..."
kubectl apply -f argocd/multi-app.yaml

echo ""
echo "=================================================================="
echo " Argo CD Setup Complete!"
echo "=================================================================="
echo "Admin username: admin"
echo -n "Admin password: "
kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d
echo ""
echo ""
echo "Next steps:"
echo "  1. Open Argo CD UI (in a separate terminal):"
echo "     kubectl port-forward svc/argocd-server -n argocd 8080:443"
echo "     Then open https://localhost:8080 in Firefox."
echo "  2. Inspect dynamically assigned NodePorts:"
echo "     kubectl get svc -n testing"
echo "     kubectl get svc -n production"
echo "  3. Port-forward testing app to localhost:5001 (or hit <NodeIP>:<NodePort>):"
echo "     kubectl port-forward svc/insurance-mlops-service -n testing 5001:80"
echo "=================================================================="
