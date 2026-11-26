# Workflows de exemplo

Os dois arquivos estão no formato **API** do ComfyUI (`/prompt`), não no formato
de arrastar e soltar da interface. Eles são deliberadamente mínimos e não foram
abertos na UI porque o SDK ainda não está instalado nesta máquina.

Para montar o grafo na interface, adicione três nós:

1. `Load Image`;
2. `Maxine Fast Upscale` ou `Maxine Super Resolution` (categoria
   **NVIDIA Maxine**);
3. `Save Image`.

Ligue `IMAGE` do `Load Image` na entrada `image` do nó Maxine, e a saída do nó
Maxine na entrada `images` do `Save Image`.

Uso via API:

```powershell
curl -X POST http://127.0.0.1:8188/prompt `
  -H "Content-Type: application/json" `
  --data-binary "@workflows\maxine_upscale_2x_api.json"
```

O nome `example.png` precisa existir em `ComfyUI/input`, ou troque o valor pelo
arquivo correto.
