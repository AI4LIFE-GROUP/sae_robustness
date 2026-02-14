import requests
import http.client

conn = http.client.HTTPSConnection("www.neuronpedia.org")

headers = { 'x-api-key': "sk-np-wrdfhPkbBtwNciVqBf98rWfvSij4aL3IOaHgOEJK0Bg0" }

conn.request("GET", "/api/feature/gpt2-small/0-res-jb/14057", headers=headers)

res = conn.getresponse()
data = res.read()
decoded = data.decode("utf-8")
# print(data.decode("utf-8"))
print(type(decoded))

# url = "https://www.neuronpedia.org/api/explanation/generate"
# headers = {
#     "Content-Type": "application/json",
#     "x-api-key": "sk-np-wrdfhPkbBtwNciVqBf98rWfvSij4aL3IOaHgOEJK0Bg0",
# }
# payload = {
#     "modelId": "gpt2-small",            # the model whose feature you’re explaining
#     "layer": "8-res-jb",                # layer slug as shown on the feature page
#     "index": 55,                        # feature (neuron) index
#     "explanationModelName": "gpt-4o-mini",  # LLM used to generate the explanation
#     "explanationType": "oai_token-act-pair" # or "oai_attention-head"
# }

# resp = requests.post(url, headers=headers, json=payload, timeout=60)
# print(resp.status_code)        # typically 200
# print(resp.text)               # often empty body for this endpoint