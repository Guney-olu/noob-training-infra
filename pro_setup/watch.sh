POD_NAME=$(kubectl get pods -l job-name=mnist-training-job-pytorch -o=jsonpath='{.items[0].metadata.name}')

kubectl logs -f $POD_NAME