# ComfyUI-Maxine-Upscaler

Nós de upscale e restauração para ComfyUI usando os filtros do NVIDIA Video
Effects (Maxine VFX), categoria **NVIDIA Maxine**:

| Nó | Filtro do SDK | Formato interno |
| --- | --- | --- |
| `MaxineFastUpscale` | `Upscale` | RGBA8 intercalado em GPU |
| `MaxineSuperResolution` | `SuperRes` | BGR planar float32 em GPU |
| `MaxineArtifactReduction` | `ArtifactReduction` | BGR planar float32 em GPU |

O import do pacote não carrega DLL e não reserva VRAM. O runtime só é aberto
quando um nó executa. Se o SDK não estiver instalado, o ComfyUI inicia normal e
o nó mostra um erro com instruções.

## Estado atual (medido em 2026-11-25)

Validado no runtime **NVIDIA Video Effects 0.7.6.0**, RTX 3070 (SM 8.6), Python
3.13 embedded do ComfyUI:

- `Upscale` 2x em 128x96: saída 256x192 correta, alpha opaco, imagem conferida.
- `SuperRes` 2x (modo 1) em 128x96: saída 256x192 correta, 275 ms na primeira
  chamada (inclui carga do modelo TRT).
- `ArtifactReduction`: funciona em 160x90 e 192x108 no modo 0. Em 128x96 o SDK
  falha com `Error while loading the TRT model (code -10)`. A faixa mínima real
  ainda está em investigação; 320x180 passou nos dois modos no primeiro probe.
- `Video Super Res` (VSR, SDK 1.x) **não existe** no runtime 0.7.6: o SDK
  responde `The requested feature is not yet implemented (code -2)`.
- Suíte: 43 testes, OK, 3 skips (o caminho "sem SDK" não se aplica com o runtime
  instalado). O teste real dos nós com tensor `IMAGE` está em
  `scripts/node_smoke_test.py` e será registrado em `reports/node-smoke-*.json`.

Evidências em `reports/probe-runtime.json`, `reports/smoke-*.json`,
`reports/probe-artifact-reduction.json` e `docs/COMPATIBILITY.md`. Nenhum tempo
de benchmark foi medido ainda.

## Requisitos

- Windows x64.
- GPU NVIDIA Turing, Ampere, Ada ou Blackwell. Validado em RTX 3070 (SM 8.6).
- ComfyUI com Python x64 (o ambiente usa Python 3.13 embedded).
- Runtime NVIDIA Video Effects instalado, com a pasta `models` ao lado de
  `NVVideoEffects.dll`.

### Instalar o runtime 0.7.6 (sem conta NGC)

Página oficial: https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/

Na seção **Video Effects → Version 0.7.6**, escolha o instalador da sua GPU:

| GPU | Arquivo |
| --- | --- |
| RTX 20 / Quadro RTX | `nvidia_video_effects_sdk_installer_v0.7.6_turing.exe` |
| RTX 30 / RTX Ampere | `nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe` |
| RTX 40 / RTX Ada | `nvidia_video_effects_sdk_installer_v0.7.6_ada.exe` |
| RTX 50 | `nvidia_video_effects_sdk_installer_v0.7.6_blackwell.exe` |

Instale no caminho padrão `C:\Program Files\NVIDIA Corporation\NVIDIA Video Effects`.
O instalador traz as DLLs, o TensorRT/CUDA privados e os modelos `.engine.trtpkg`.
Não altera driver. Não precisa de API key, login, `pip install` nem compilação.

### SDK 1.x (NGC) — não validado aqui

O VFX SDK atual (1.3.0) sai do NGC e exige assinatura (NVIDIA AI Enterprise ou
NVIDIA Developer Program): https://catalog.ngc.nvidia.com/orgs/nvidia/maxine/resources/vfx_sdk_core/-
Ele adiciona o filtro `Video Super Res`, que este backend **não** usa: o código
foi escrito e validado contra os filtros `Upscale`, `SuperRes` e
`ArtifactReduction` do runtime 0.7.6.

## Instalação da extensão

Clone ou copie para a pasta `custom_nodes` do seu ComfyUI:

```text
# ComfyUI Portable (Windows)
ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI-Maxine-Upscaler

# ComfyUI padrão
%USERPROFILE%\AppData\Local\ComfyUI\custom_nodes\ComfyUI-Maxine-Upscaler
# ou
~/ComfyUI/custom_nodes/ComfyUI-Maxine-Upscaler
```

Reinicie o ComfyUI. Os três nós aparecem em **NVIDIA Maxine**.

## Configuração

Normalmente nada precisa ser configurado: o runtime é encontrado no caminho
padrão e `ModelDir` é preenchido automaticamente com a pasta `models` ao lado da
DLL (sem isso, os filtros TRT falham com `file could not be found`).

Ordem de descoberta:

1. `sdk_root` de `config.json` ou `config.local.json`;
2. variável `MAXINE_SDK_ROOT`;
3. variável oficial `NV_VIDEO_EFFECTS_PATH`;
4. `C:\Program Files\NVIDIA Corporation\NVIDIA Video Effects`;
5. pastas `sdk` e `third_party\maxine` dentro da extensão.

Exemplo de `config.json` (caminho padrão do instalador público 0.7.6):

```json
{
  "sdk_root": "C:\\Program Files\\NVIDIA Corporation\\NVIDIA Video Effects",
  "gpu_device": 0,
  "max_cached_sessions": 1,
  "log_level": "info"
}
```

> **Nota:** o instalador público usa esse caminho exato. Se instalou em outro local, ajuste `sdk_root` ou defina a variável de ambiente `MAXINE_SDK_ROOT`.

| Campo | Padrão | Função |
| --- | --- | --- |
| `sdk_root` | descoberto | pasta que contém `NVVideoEffects.dll` |
| `model_dir` | descoberto | sobrescreve a pasta de modelos |
| `gpu_device` | `0` | índice da GPU |
| `max_cached_sessions` | `1` | sessões Maxine mantidas na VRAM |
| `log_level` | `warning` | nível de log do Python |

A extensão não lê `NGC_CLI_API_KEY` e não chama nenhuma API NVIDIA em runtime.

## Uso

### Maxine Fast Upscale

Entrada `IMAGE`, `scale` (`4/3x`, `1.5x`, `2x`, `3x`, `4x`) e `strength`
(0.0–1.0, padrão 0.4). Aceita qualquer resolução de entrada. A razão precisa ser
exata: em `4/3x`, largura e altura divisíveis por 3; em `1.5x`, por 2.

### Maxine Super Resolution

Entrada `IMAGE`, `scale` e `mode`:

- `0`: menos enhancement, remove mais artefatos de compressão (vídeo de baixa
  qualidade);
- `1`: mais enhancement, indicado para vídeo limpo ou lossless (padrão).

Mínimo 90x90. Tetos documentados: 3840 px de maior lado em `4/3x`, `1.5x` e `2x`;
1280 px em `3x`; 960 px em `4x`. Os modelos instalados no 0.7.6 são `SR_2x`,
`SR_3x` e `SR_4x`. O filtro não tem `Strength`; o backend converte RGBA8 para
BGR planar float32 na GPU via `NvCVImage_Transfer`.

### Maxine Artifact Reduction

Entrada `IMAGE` e `mode` (`0` mais leve, `1` mais agressivo). **Não muda a
resolução.** Remove blocking, ringing e mosquito noise de H.264. Faixa
documentada: 90p a 1080p, largura e altura preferencialmente múltiplos de 8.
Na prática, 128x96 falha na carga do modelo TRT; 160x90 e 192x108 passaram no
modo 0. O mínimo real e o comportamento em retrato ainda serão medidos.

## Testes e validação

Execute a partir da raiz do repo clonado (dentro de `ComfyUI/custom_nodes/ComfyUI-Maxine-Upscaler`):

```powershell
# Se usa ComfyUI Portable, o Python está em ../python_embeded/python.exe
..\..\python_embeded\python.exe -m unittest discover -s tests -v
..\..\python_embeded\python.exe scripts\smoke_test.py --all --width 320 --height 180
..\..\python_embeded\python.exe scripts\node_smoke_test.py
..\..\python_embeded\python.exe scripts\probe_runtime.py
```

`smoke_test.py` executa os três filtros de verdade e grava JSON + PNG em
`reports/`. `node_smoke_test.py` usa os três nós com tensor `IMAGE`, lote de dois
frames e valida ordem/canais. `probe_runtime.py` lista os seletores que o runtime
instalado aceita. `probe_artifact_reduction.py` mede a faixa de tamanhos do
ArtifactReduction.

## Benchmark

```powershell
..\..\python_embeded\python.exe scripts\benchmark.py `
  --width 1280 --height 720 --repeats 3 `
  --real-esrgan-model "..\..\ComfyUI\models\upscale_models\RealESRGAN_x2.pth"
```

Compara `MaxineFastUpscale` e `MaxineSuperResolution` com o mesmo tensor CPU
`[1,H,W,3]` e a mesma saída 2x. Mede a chamada completa (incluindo conversões e
transferências), com inicialização fria, aquecimento e mediana de 3 repetições,
e grava CSV, JSON e Markdown em `reports/`. Se um backend falhar, a linha fica
`failed`/`skipped`. Nenhum número é estimado.

## Solução de problemas (erros reais observados)

- **`Could not create the Maxine effect ... code -2`**: o filtro não existe
  nesse runtime. `Video Super Res` exige SDK 1.x; use `SuperRes`.
- **`Loading the ... model failed: The file could not be found (code -13)`**:
  `ModelDir` não chegou ao SDK. Deixe `model_dir` em branco para usar a
  descoberta automática, ou aponte para a pasta que contém os `.engine.trtpkg`.
- **`Setting NVVFX_MODEL_DIRECTORY failed ... code -5`**: o filtro `Upscale` não
  aceita `ModelDir`. O backend já só envia esse parâmetro aos filtros TRT.
- **`Loading the artifact_reduction model failed: Error while loading the TRT
  model (code -10)`**: entrada fora do perfil do engine. 128x96 falha; 160x90 ou
  maior funciona.
- **`Not enough free system RAM`**: o guarda exige folga de 512 MiB além dos
  buffers. Feche aplicativos pesados e rode de novo.
- **`Not enough free VRAM`**: feche outros trabalhos na GPU, reduza a imagem ou
  mantenha `max_cached_sessions: 1`.
- **`is not divisible by 3`**: recorte ou redimensione antes do nó `4/3x`.

## Estrutura

```text
ComfyUI-Maxine-Upscaler/
  __init__.py            registro dos nós, sem carregar DLL
  nodes.py               nós ComfyUI
  maxine_backend.py      bindings ctypes, sessões, cache, conversões de formato
  image_utils.py         tensores, conversão RGBA, geometria
  memory_manager.py      estimativa e guarda de memória
  config.py              descoberta do SDK e configuração
  docs/                  compatibilidade e status
  scripts/               diagnose, smoke test, probes e benchmark
  tests/                 testes sem SDK
  workflows/             grafos no formato API do ComfyUI
  reports/               ambiente e resultados medidos
  downloads/             instalador do runtime (não redistribuído)
```
