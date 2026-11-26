# Status do desenvolvimento

Atualizado em **2026-11-25**.

## Resumo

A extensão tem três nós implementados na categoria `NVIDIA Maxine`:
`MaxineFastUpscale`, `MaxineSuperResolution` e `MaxineArtifactReduction`.
O backend usa `ctypes`, sem etapa de compilação, e carrega as DLLs somente na
primeira execução.

Há inferência real comprovada no runtime **NVIDIA Video Effects 0.7.6.0** para
`Upscale`, `SuperRes` e `ArtifactReduction`. Os três nós funcionam com tensores
`IMAGE` do ComfyUI (batch, ordem dos frames, canais RGB validados). Benchmark
contra Real-ESRGAN executado com 3 repetições e mediana.

## Ambiente validado

- Windows 11, RTX 3070 8 GB (Ampere, SM 8.6), 16 GB RAM.
- Python embedded 3.13.14, PyTorch 2.14.1+cu130, ComfyUI 0.45.0.
- Runtime: `C:\Program Files\NVIDIA Corporation\NVIDIA Video Effects`.
- Versão reportada por `NvVFX_GetVersion`: `0.7.6.0`.
- Modelos TRT instalados na subpasta `models`, incluindo `SR_2x`, `SR_3x`,
  `SR_4x` e `AR` para SM 8.6.
- O filtro `Video Super Res` do SDK 1.x não existe nesse runtime.

## Evidência de testes unitários

- Python: `python_embeded\python.exe` (relativo à raiz do ComfyUI Portable) ou `python` no PATH.
- Comando: `python -m unittest discover -s tests -v` (execute na raiz do repo).
- Resultado: **43 testes, OK, 3 skips, 0 falhas, 0 erros**, em 0.049 s.
- Os três skips são os testes do caminho "SDK ausente", incompatíveis com o
  runtime instalado.
- Cobertura: geometria racional, conversão RGB↔RGBA8, layout de `NvCVImage`
  (64 bytes, offsets), cópia de linhas com pitch e entrada não contígua,
  descoberta do SDK, status sem carregar DLL, erro acionável sem SDK, helpers do
  benchmark, import do pacote como o ComfyUI faz, propagação de `ModelDir`,
  formatos BGR/float32/planar, limites do ArtifactReduction e estimativa dos
  buffers.

## Inferência real medida

| Filtro | Entrada | Configuração | Resultado | Evidência |
| --- | --- | --- | --- | --- |
| `Upscale` | 128x96 RGBA8 | 2x, `Strength=0.4` | 256x192, shape/dtype/alpha/sinal OK; 5804.595 ms (primeira) | `reports/smoke-20261125T175612Z.json` |
| `SuperRes` | 128x96 RGBA8 | 2x, modo 1 | 256x192, shape/dtype/alpha/sinal OK; 275.138 ms (primeira) | `reports/smoke-20261125T173030Z.json` |
| `ArtifactReduction` | 160x90 RGBA8 | modo 0 | 160x90, saída com sinal | `reports/probe-artifact-reduction.json` |
| `ArtifactReduction` | 192x108 RGBA8 | modo 0 | 192x108, saída com sinal | `reports/probe-artifact-reduction.json` |

Os PNGs de entrada, Upscale e SuperRes foram abertos e conferidos visualmente.
Não houve troca visível de canais RGB/BGR nem saída vazia.

## Nós com tensor IMAGE do ComfyUI (batch, ordem, canais)

| Nó | Entrada | Saída | Tempo (ms) | Frame order / canais |
| --- | --- | --- | --- | --- |
| `MaxineFastUpscale` | 2×[192,108,3] | 2×[384,216,3] | 144.7 | frame 0 = vermelho, frame 1 = azul |
| `MaxineSuperResolution` | 2×[128,96,3] | 2×[256,192,3] | 125.1 | frame 0 = vermelho, frame 1 = azul |
| `MaxineArtifactReduction` | 2×[320,180,3] | 2×[320,180,3] | 37.2 | frame 0 = vermelho, frame 1 = azul |

Evidência: `reports/node-smoke-20261125T183823Z.json` (pasta do projeto) e
`reports/node-smoke-20261125T184013Z.json` (pasta `custom_nodes`).

## Benchmark justo (1280x720 → 2560x1440, 3 repetições, mediana)

| Backend | Status | Frio (ms) | Mediana (ms) | FPS | Speedup vs Real-ESRGAN | Economia |
| --- | --- | --- | --- | --- | --- | --- |
| `maxine_upscale_2x` | ok | 75.71 | **51.16** | 19.55 | **21.02x** | 95.2% |
| `maxine_super_resolution_2x` | ok | 182.11 | **60.28** | 16.59 | **17.84x** | 94.4% |
| `real_esrgan_x2` | ok | 1828.02 | 1075.36 | 0.93 | — | — |

Evidência completa: `reports/benchmark-20261125-153935.json/.csv/.md`.

## Falhas reais encontradas e correções

1. **`ModelDir` não chegava à sessão.** `resolve_layout` encontrava `models`,
   mas o backend passava `config.model_dir`, normalmente `None`. Os filtros TRT
   falhavam com `file could not be found (code -13)`. Corrigido e coberto por
   `tests/test_model_dir.py`.
2. **`Upscale` rejeita `ModelDir`.** Depois da correção, esse filtro respondeu
   `invalid selector ... (code -5)`. O backend agora envia `ModelDir` somente a
   `SuperRes` e `ArtifactReduction`; o smoke posterior do Upscale passou.
3. **Formato legado.** `SuperRes` e `ArtifactReduction` exigem BGR planar
   float32. O backend agora usa `NvCVImage_Transfer` na GPU para RGBA8 → BGR
   float32 e para a conversão inversa.
4. **Perfil do ArtifactReduction.** 128x96 falha com `Error while loading the
   TRT model (code -10)`; 160x90 e 192x108 passaram no modo 0. O sweep para
   delimitar o mínimo continua pendente.
5. **Pouca RAM livre.** Durante o sweep, o guarda recusou novas sessões com
   aproximadamente 424–427 MiB livres e exigência de 512 MiB de folga. O usuário
   optou por liberar RAM antes da repetição. Nenhum processo foi encerrado pelo
   agente.

## Instalação no ComfyUI

Versão final sincronizada para a pasta `custom_nodes` do ComfyUI:

```text
# ComfyUI Portable (Windows)
ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI-Maxine-Upscaler

# ComfyUI padrão
%USERPROFILE%\AppData\Local\ComfyUI\custom_nodes\ComfyUI-Maxine-Upscaler
# ou
~/ComfyUI/custom_nodes/ComfyUI-Maxine-Upscaler
```

Import executado pelo loader real, os três nós aparecem na categoria
**NVIDIA Maxine** em `/object_info`. 43 testes unitários e 3 smoke tests de nó
passam nessa cópia. Nenhuma alteração no núcleo do ComfyUI, outros custom nodes,
drivers ou Windows.

## Decisões técnicas

- API V1 do ComfyUI, com `NODE_CLASS_MAPPINGS` e display names.
- Import sem DLL, sem CUDA e sem reserva de VRAM.
- Uma sessão por efeito/geometria/configuração, buffers reutilizados e cache LRU
  (`max_cached_sessions`, padrão 1).
- Entrada e saída externas RGBA8; staging CPU explícito.
- Conversão interna para BGR planar float32 somente nos filtros que a exigem.
- `Strength` somente no Upscale, antes de `NvVFX_Load`.
- `Scale` não é necessário: o fator vem das dimensões de entrada e saída.
- Sem fallback silencioso para CPU, interpolação ou outro modelo.
- Erros nativos e bloqueios de memória permanecem visíveis.

## Pendências

1. Repetir o sweep do ArtifactReduction com RAM disponível e consolidar o smoke
   dos três filtros em 320x180.
2. Testar outras escalas do SuperRes; somente 2x foi executada até agora.
3. Validar os workflows JSON no ComfyUI local via API.
4. Medir qualidade visual (PSNR/SSIM, inspeção temporal) se houver referência
   ground-truth adequada.
5. Testar em resoluções retrato 9:16 e cenas de 5–8 segundos para confirmar
   estabilidade temporal.

Nenhum número de desempenho foi inventado. Todos os tempos acima são medições
reais.