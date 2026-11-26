# Compatibilidade e APIs confirmadas

Última verificação: **2026-11-25**. Cada fato tem a fonte ao lado. Onde a
documentação e o runtime divergem, a divergência está registrada e o código
segue o comportamento medido no runtime instalado.

## Ambiente validado

| Item | Valor | Fonte |
| --- | --- | --- |
| Windows | 11, build 10.0.26300 | `reports/environment.json` |
| Python do ComfyUI | 3.13.14 embedded, x64 | `reports/environment.json` |
| PyTorch | 2.14.1+cu130 | `reports/environment.json` |
| CUDA runtime | 13.0 | `reports/environment.json` |
| GPU | NVIDIA GeForce RTX 3070, 8 GB, CC 8.6, 46 SM | `reports/environment.json` |
| Driver | 621.24 | `nvidia-smi` em `reports/environment.json` |
| RAM | 16 GB | `reports/environment.json` |
| ComfyUI | 0.45.0 | `reports/environment.json` |
| Runtime Maxine VFX | **0.7.6.0** instalado | `reports/probe-runtime.json` |
| CMake / MSVC | ausentes e não necessários | backend usa `ctypes` |

O `reports/environment.json` foi gerado antes da instalação do runtime e ainda
mostra `maxine.installed: false`. O estado atual está comprovado por
`reports/probe-runtime.json` e pelos smoke tests.

## Runtime instalado

- Raiz: `C:\Program Files\NVIDIA Corporation\NVIDIA Video Effects`.
- O caminho padrão contém espaços; todas as chamadas usam caminhos absolutos e
  `os.add_dll_directory`, sem depender do diretório corrente.
- DLL principal: `NVVideoEffects.dll`.
- DLL de imagens: `NVCVImage.dll`.
- Modelos: subpasta `models` ao lado das DLLs.
- Versão reportada por `NvVFX_GetVersion`: `0.7.6.0`.
- Instalador usado: `nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe`.
- O runtime usa CUDA e TensorRT privados, distribuídos pelo próprio instalador.
- Não há pasta `features`; ela pertence ao layout NGC do SDK 1.x. Por isso
  `features_available` aparece `false` no status mesmo com todos os filtros
  usados funcionando. Esse campo não é uma prova de indisponibilidade.
- O proxy oficial carrega DLLs em runtime com `LoadLibrary` + `GetProcAddress`.
  Esta extensão faz o equivalente com `ctypes`; não precisa de import library
  nem compilação.
- Não há modelo `VSR_*` instalado. O filtro novo `Video Super Res` do SDK 1.x não
  está disponível neste runtime.

Fontes do proxy:

- https://github.com/NVIDIA-Maxine/Maxine-VFX-SDK/blob/main/nvvfx/src/NVVideoEffectsProxy.cpp
- https://github.com/NVIDIA-Maxine/Maxine-VFX-SDK/blob/main/nvvfx/src/nvCVImageProxy.cpp
- https://github.com/NVIDIA-Maxine/VFX-SDK-Samples/blob/main/cmake/FindVFXSDK.cmake

## Struct `NvCVImage`

Layout confirmado em `nvvfx/include/nvCVImage.h`:

```c
unsigned int width;
unsigned int height;
signed int pitch;
NvCVImage_PixelFormat pixelFormat;
NvCVImage_ComponentType componentType;
unsigned char pixelBytes;
unsigned char componentBytes;
unsigned char numComponents;
unsigned char planar;
unsigned char gpuMem;
unsigned char colorspace;
unsigned char reserved[2];
void *pixels;
void *deletePtr;
void (*deleteProc)(void *p);
unsigned long long bufferBytes;
```

- `sizeof(NvCVImage) == 64` em x64, `pixels` no offset 32.
- Formatos usados: `NVCV_RGBA = 6`, `NVCV_BGR = 5`.
- Tipos usados: `NVCV_U8 = 1`, `NVCV_F32 = 7`.
- Layouts usados: `NVCV_CHUNKY = 0`, `NVCV_PLANAR = 1`.
- Memória: `NVCV_CPU = 0`, `NVCV_GPU/NVCV_CUDA = 1`.
- `NvCVImage_Alloc(im, width, height, format, type, layout, memSpace, alignment)`.
- `NvCVImage_Transfer(src, dst, scale, stream, tmp)`.
- `NvCVImage_Dealloc(im)`.

O sample oficial de Upscale usa buffers RGBA8 intercalados em GPU com
`alignment = 32` e um buffer temporário GPU.

Fonte: https://github.com/NVIDIA-Maxine/Maxine-VFX-SDK/blob/main/nvvfx/include/nvCVImage.h

## Seletores e parâmetros

Strings usadas pelo backend:

| Constante | String | Uso |
| --- | --- | --- |
| `NVVFX_FX_SR_UPSCALE` | `Upscale` | filtro Upscale |
| `NVVFX_FX_SUPER_RES` | `SuperRes` | Super Resolution legado |
| `NVVFX_FX_ARTIFACT_REDUCTION` | `ArtifactReduction` | redução de artefatos |
| `NVVFX_INPUT_IMAGE_0` | `SrcImage0` | imagem de entrada |
| `NVVFX_OUTPUT_IMAGE_0` | `DstImage0` | imagem de saída |
| `NVVFX_MODEL_DIRECTORY` | `ModelDir` | pasta de modelos |
| `NVVFX_STRENGTH` | `Strength` | força do Upscale |
| `NVVFX_SCALE` | `Scale` | fator de escala |
| `NVVFX_MODE` | `Mode` | modo do SuperRes/ArtifactReduction |
| `NVVFX_GPU` | `GPU` | GPU preferida |
| `NVVFX_CUDA_STREAM` | `CudaStream` | stream CUDA |

Funções usadas:

- `NvVFX_CreateEffect(selector, &handle)`
- `NvVFX_SetString(handle, "ModelDir", path)`
- `NvVFX_SetF32(handle, "Strength"|"Scale", value)`
- `NvVFX_SetU32(handle, "Mode"|"GPU", value)`
- `NvVFX_SetImage(handle, "SrcImage0"|"DstImage0", &image)`
- `NvVFX_SetCudaStream(handle, "CudaStream", stream)`
- `NvVFX_Load(handle)`
- `NvVFX_Run(handle, async)`
- `NvVFX_DestroyEffect(handle)`
- `NvCV_GetErrorStringFromCode(status)`

## Seletores aceitos pelo runtime 0.7.6

`reports/probe-runtime.json` mediu o resultado de `NvVFX_CreateEffect`:

| Seletor | Resultado |
| --- | --- |
| `Upscale` | aceito |
| `SuperRes` | aceito |
| `ArtifactReduction` | aceito |
| `Denoising` | aceito |
| `Video Super Res` | `code -2`, feature não implementada |
| `VideoSuperRes` | `code -2`, feature não implementada |
| `Super Res` | `code -2`, feature não implementada |
| `Artifact Reduction` | `code -2`, feature não implementada |
| `Green Screen` | `code -2`, feature não implementada |
| `Background Blur` | `code -2`, feature não implementada |

Os nomes sem espaço (`SuperRes`, `ArtifactReduction`) são os corretos neste
runtime. A documentação 1.3.0 usa `"Video Super Res"` para o filtro novo, que
não existe no 0.7.6.

## Formatos por filtro

| Filtro | Entrada e saída no SDK | Resolução |
| --- | --- | --- |
| `Upscale` | RGBA8 intercalado, GPU | muda por fator racional |
| `SuperRes` | BGR planar float32, GPU | muda por fator 2x/3x/4x |
| `ArtifactReduction` | BGR planar float32, GPU | não muda |

O backend mantém a fronteira ComfyUI em RGBA8 e usa `NvCVImage_Transfer` na GPU
para converter formatos:

```text
RGBA8 chunky GPU --(scale 1/255)--> BGR F32 planar GPU -> efeito
BGR F32 planar GPU --(scale 255)--> RGBA8 chunky GPU -> staging CPU
```

Nenhum buffer float32 por frame é montado na CPU. O alpha da saída dos filtros
legados é forçado a 255, porque `NvCVImage_Transfer` normalmente não preenche o
alpha de um destino RGBA.

## Parâmetros validados

### Upscale

- `Strength` é enviado antes de `NvVFX_Load`; padrão 0.4.
- `Scale` não é necessário: o SDK deriva o fator das dimensões. Enviar `Scale`
  é tolerado e ignorado, mas o backend não usa esse parâmetro.
- `ModelDir` **não é aceito** por este filtro: retorna `code -5`
  (`invalid selector for this effect`). O backend não envia `ModelDir` ao
  Upscale.
- Entrada RGBA8 e saída RGBA8.
- Fatores documentados: 4/3x, 1.5x, 2x, 3x, 4x. Somente 2x foi executado de
  verdade até agora.

### SuperRes

- Exige BGR planar float32 em GPU.
- Modos 0 e 1, selecionados por `Mode`.
- Entrada mínima documentada: 90x90.
- Modelos instalados: `SR_2x`, `SR_3x`, `SR_4x` para SM 8.6.
- Somente 2x, modo 1, foi executado de verdade até agora.
- `ModelDir` é obrigatório na prática. Sem ele o runtime procura `./models` e
  falha com `the file could not be found (code -13)`.

### ArtifactReduction

- Exige BGR planar float32 em GPU.
- Modos 0 e 1, selecionados por `Mode`.
- Não altera a resolução.
- Faixa documentada: 90p a 1080p.
- `ModelDir` também é necessário.
- Resultado empírico parcial:
  - 128x96: falha na carga do engine TRT, `code -10`.
  - 160x90: passou no modo 0.
  - 192x108: passou no modo 0.
  - 320x180: passou nos modos 0 e 1 no primeiro probe; a evidência será
    repetida e consolidada.
- O mínimo real do perfil TRT ainda está em investigação. Não trate 90x90 como
  garantia prática só porque está na documentação.

## `ModelDir`

O runtime 0.7.6 precisa da pasta `models` para os filtros TensorRT. O backend:

1. descobre a pasta ao lado da DLL;
2. guarda o caminho no objeto de bibliotecas carregadas;
3. envia `NvVFX_SetString(handle, "ModelDir", path)` somente a `SuperRes` e
   `ArtifactReduction`;
4. permite sobrescrever com `model_dir` no `config.json`.

Esse fluxo foi criado após uma falha real: o backend recebia `None` e o SDK não
achava `SR_2x_con_86.engine.trtpkg`. Há teste de regressão em
`tests/test_model_dir.py`.

## Limites documentados e medições

- Upscale: sem limite de resolução documentado para os fatores; a razão entre
  saída e entrada precisa ser exata.
- Super Resolution legado: 90x90 mínimo; tetos usuais de 2160p em 2x, 720p em
  3x e 540p em 4x.
- ArtifactReduction: 90p a 1080p; prefere largura e altura múltiplas de 8.
- As mensagens da DLL para `ArtifactReduction` confirmam BGR F32 planar, faixa
  de 90p a 1080p e alinhamento preferencial de 8 pixels.
- O guarda de memória exige 512 MiB de RAM livre além dos buffers estimados.
  Com 424–427 MiB livres, ele recusou novas sessões. Isso é proteção, não falha
  do SDK.

## O que ainda não foi validado

- Execução dos nós pelo tensor `IMAGE` do ComfyUI após as últimas correções.
- Escalas 3x, 4x, 1.5x e 4/3x.
- Limite mínimo real do ArtifactReduction e imagens retrato.
- Workflows dentro da API do ComfyUI local.
- Benchmark contra Real-ESRGAN.

Esses itens só entram como suporte validado depois de medidos. Nenhum resultado
foi inventado.
