# INSTRUÇÕES PARA O OPENCODE — ComfyUI-Maxine-Upscaler

**Versão da especificação:** 1.0 · 25/11/2026  
**Plataforma prioritária:** Windows x64, GPU NVIDIA RTX, ComfyUI local (incluindo Portable).  
**Objetivo:** desenvolver, instalar e validar uma extensão reutilizável do ComfyUI para upscale de imagens e frames de vídeo com NVIDIA Maxine VFX SDK.

> Este arquivo é uma especificação de desenvolvimento para um agente de programação. Não é um Custom Node já implementado. Os nomes e parâmetros da interface abaixo são propostas; as APIs nativas e os recursos disponíveis devem ser confirmados na versão efetivamente instalada do SDK.

## 1. Missão do agente

Atue como engenheiro de software sênior especializado em Python, C++, CUDA, TensorRT, PyTorch, processamento de vídeo e extensões do ComfyUI. Implemente uma solução real, funcional, modular e testável; não se limite a apresentar um plano, pseudocódigo ou mockup.

Crie um pacote independente chamado `ComfyUI-Maxine-Upscaler` que possa ser colocado em `ComfyUI/custom_nodes/` e utilizado em diferentes workflows sem modificar o código principal do ComfyUI. O usuário deve poder pesquisar pelo nó, adicioná-lo ao grafo e conectar uma saída `IMAGE` diretamente à entrada do Maxine. O resultado deve ser outra saída `IMAGE`, compatível com os nós usuais de salvamento, upscale posterior, interpolação e montagem de vídeo.

O objetivo é oferecer uma alternativa ao Real-ESRGAN, com prioridade para velocidade, preservação visual, estabilidade e uso controlado da memória. Não afirme que Maxine é mais rápido ou superior sem benchmarks locais equivalentes.

### Contexto de uso

- Geração de animações local com Wan 2.2, MiniMax H3 e outros modelos que produzem imagens ou frames decodificados.
- Cenas verticais 9:16 e horizontais 16:9, inclusive desenhos 2D, animação 3D e conteúdo realista.
- Uso em lotes de frames de cenas de 5 a 8 segundos, além de imagens individuais e sequências maiores.
- O usuário já utiliza GPU Unlock em seu ambiente. Não altere esse mecanismo, drivers ou configurações da GPU; detecte o ambiente real e teste a integração como está.
- A GPU, a VRAM, a RAM, o diretório do ComfyUI e as versões atuais do software devem ser detectados; não presuma que uma placa mencionada em outra ocasião seja a instalada hoje.

## 2. Fontes oficiais obrigatórias

Consulte as fontes abaixo antes de escrever o backend. Registre em `docs/COMPATIBILITY.md` as versões, commits, URLs e APIs realmente utilizadas. Não misture headers, exemplos, DLLs, modelos ou dependências de versões incompatíveis.

| Referência | URL |
|---|---|
| Repositório original Maxine VFX SDK | https://github.com/NVIDIA-Maxine/Maxine-VFX-SDK |
| Exemplos atuais do SDK | https://github.com/NVIDIA-Maxine/VFX-SDK-Samples |
| Documentação atual do VFX SDK | https://docs.nvidia.com/maxine/vfx/latest/index.html |
| Instalação Windows | https://docs.nvidia.com/maxine/vfx/latest/WindowsVFXSDK/InstalltheVFXSDK.html |
| Upscale | https://docs.nvidia.com/maxine/vfx/latest/Filters/Upscale.html |
| Super Resolution | https://docs.nvidia.com/maxine/vfx/latest/Filters/SuperResolution.html |
| Exemplo UpscalePipelineApp | https://github.com/NVIDIA-Maxine/VFX-SDK-Samples/tree/main/apps/UpscalePipelineApp |
| Guia de programação legado (somente para versão compatível) | https://docs.nvidia.com/deeplearning/maxine/vfx-sdk-programming-guide/index.html |
| Propriedades de Custom Nodes | https://docs.comfy.org/custom-nodes/backend/server_overview |
| Formato IMAGE no ComfyUI | https://docs.comfy.org/custom-nodes/backend/images_and_masks |
| Código ComfyUI | https://github.com/Comfy-Org/ComfyUI |
| Referência de memória do ComfyUI | https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_management.py |

### Fatos técnicos verificados na documentação

- O repositório original contém código de API/proxy e exemplos; os binários e modelos do SDK são distribuídos separadamente. A licença MIT do código público não implica licença MIT para os modelos e bibliotecas proprietários.
- A distribuição atual documentada utiliza SDK Core e features individuais via NVIDIA NGC. Identificadores publicados incluem `nvvfxupscale` e `nvvfxvideosuperres`.
- O filtro Upscale oferece multiplicadores 4/3, 1,5, 2, 3 e 4, com dimensões inteiras e proporção exata entre entrada e saída. Seu parâmetro de intensidade vai de 0 a 1 (padrão documentado 0,4). A interface documentada recebe e devolve RGBA intercalado de 8 bits em buffer GPU.
- Super Resolution utiliza buffers GPU BGR planar float32. A documentação diferencia o modo 0, voltado a reduzir artefatos, do modo 1, voltado a maior realce em fontes de melhor qualidade.
- A tabela de Super Resolution documenta entradas a partir de 90 × 90 e limites de resolução dependentes da escala: até 2160p para 4/3, 1,5 e 2; até 720p para 3; até 540p para 4. Não trate esses limites como garantia de suporte para qualquer proporção ou GPU; confirme geometria, versão e restrições locais.
- Artifact Reduction é uma feature do repositório original/guia legado. Não está garantida como feature independente na distribuição atual. Só habilite esse nó se a versão instalada oferecer a API e os modelos correspondentes.
- A interface `IMAGE` do ComfyUI utiliza tensor PyTorch `[B,H,W,3]`. A convenção é RGB e valores de imagem normalizados. Os formatos do SDK não são diretamente intercambiáveis com esse tensor.

Os fatos acima são um ponto de partida, não substituem a inspeção dos headers e testes do SDK instalado. Se houver divergência, documente a versão e siga a documentação correspondente.

## 3. Pré-requisitos e diagnóstico do ambiente

Antes de instalar ou modificar qualquer coisa:

1. Localize a raiz real do ComfyUI e o Python utilizado pelo processo. Para Portable, normalmente há `python_embeded/python.exe` ao lado da pasta `ComfyUI`, mas confirme.
2. Registre GPU, driver, VRAM total/disponível, arquitetura e compute capability. Use `nvidia-smi` e, quando disponível, o próprio Python do ComfyUI com `torch.cuda.get_device_properties()`.
3. Registre versão do Windows, Python, PyTorch, CUDA reportada pelo PyTorch, ComfyUI, CMake, compilador MSVC x64 e SDK Maxine. A versão CUDA do driver não é necessariamente a versão do toolkit nem do PyTorch.
4. Descubra se SDK Core, features, modelos e bibliotecas já estão instalados; use caminhos explicitamente configurados e documentação oficial. Verifique existência, arquitetura, dependências e versão dos binários.
5. Verifique requisitos por feature e GPU. Não assuma que toda arquitetura RTX suporta todos os efeitos de todas as versões.
6. Verifique espaço disponível em disco e memória. Não baixe todos os modelos indiscriminadamente.
7. Crie `reports/environment.json` (sem segredos) e informe bloqueios encontrados.

Se faltar SDK ou compilador, forneça instruções concretas para obtê-los de origem oficial. A instalação atual do SDK pode exigir credencial NGC: o usuário deve obtê-la e informá-la localmente por mecanismo seguro. Não confunda chave NVIDIA Build com chave NGC. Nunca imprima, salve no repositório ou solicite que o usuário cole credenciais em um chat. Não altere permanentemente a política de execução do PowerShell.

### Segurança e escopo de alterações

- Trabalhe na pasta do projeto, mantendo mudanças pequenas e reversíveis. Use ferramentas somente com as permissões concedidas pelo usuário.
- Não modifique `C:\Windows`, registro, segurança do Windows, BIOS, driver, configuração global do OpenCode ou outros custom nodes.
- Não sobrescreva a instalação principal do ComfyUI, não desinstale Real-ESRGAN e não faça upgrade global de Python, PyTorch ou CUDA.
- Solicite aprovação para instalações de dependências externas, alterações fora do projeto ou operações destrutivas. Nunca contorne permissões.
- Não execute scripts remotos não auditados. Não distribua DLLs/modelos NVIDIA sem verificar a licença e as regras de redistribuição/branding.

## 4. Arquitetura proposta

```text
ComfyUI (IMAGE: RGB, BHWC)
    |
    v
Custom Node Python (validação, escala, progresso, memória)
    |
    v
Backend Python (ctypes + contrato ABI; carregamento sob demanda)
    |
    v
Bridge C++ x64 (C ABI, RAII, tratamento de erros)
    |
    v
NVIDIA Maxine VFX SDK + runtime/feature oficial
    |
    v
Conversão de saída -> IMAGE (RGB, BHWC, float32)
    |
    v
Save Image / Video Combine / demais nós
```

### Estratégia de implementação

**Fase inicial:** valide o SDK com a aplicação de exemplo oficial e um frame RGB conhecido. Use essa referência para construir um backend mínimo que funcione. Uma implementação temporária por subprocesso com imagens sem perdas pode servir como prova de conceito, mas não deve virar o caminho padrão de processamento de cada frame. Não use vídeo comprimido intermediário no backend final.

**MVP:** implemente ponte C++ com ABI C e buffers CPU contíguos, conversões explícitas e transferência para GPU. Use uma sessão de efeito por execução, reutilize buffers e contexto em todos os frames compatíveis. A escolha de `ctypes` evita exigir uma extensão vinculada a uma versão específica do Python; não elimina a necessidade de runtime nativo compatível.

**Otimização posterior:** avalie interoperabilidade direta com tensores CUDA do PyTorch, streams e ponte sem cópias somente se houver API suportada e testes de sincronização, device, stride, lifetime e compatibilidade. Não prometa zero-copy antecipadamente. Se houver colisão entre DLLs de CUDA/TensorRT do ComfyUI e do Maxine ou falha nativa não isolável, avalie um worker persistente separado por processo, com IPC local, buffers compartilhados e protocolo versionado; compare o overhead. Nunca mate processos de terceiros.

## 5. Estrutura dos arquivos

```text
ComfyUI-Maxine-Upscaler/
  __init__.py
  nodes.py
  maxine_backend.py
  image_utils.py
  memory_manager.py
  config.py
  config.example.json
  requirements.txt
  README.md
  LICENSE
  .gitignore
  native/
    CMakeLists.txt
    include/maxine_bridge.h
    src/maxine_bridge.cpp
  scripts/
    diagnose.py
    build.ps1
    install.ps1
    benchmark.py
  tests/
    test_image_utils.py
    test_nodes.py
    test_backend_mock.py
    test_backend_gpu.py
  workflows/
    upscale_image.json
    upscale_frames.json
  docs/
    COMPATIBILITY.md
    TROUBLESHOOTING.md
  reports/
    environment.json
    benchmark.csv
```

Adapte a organização se necessário, mantendo as responsabilidades separadas. Não inclua credenciais, modelos proprietários, grandes vídeos de teste ou dependências binárias não autorizadas no Git. Os relatórios devem ser gerados pelos testes, não preenchidos com valores fictícios.

## 6. Nós e interface gráfica

Categoria: `NVIDIA Maxine`. Nomes pesquisáveis: `Maxine Upscale`, `Maxine Super Resolution` e `Maxine Artifact Reduction` (condicional). IDs internos estáveis, por exemplo `MaxineFastUpscale`, `MaxineSuperResolution`, `MaxineArtifactReduction`.

### 6.1 Maxine Upscale — prioridade de velocidade (MVP obrigatório)

| Parâmetro | Tipo ComfyUI | Padrão / comportamento |
|---|---|---|
| `image` | IMAGE | Obrigatório; imagem ou lote de frames |
| `scale` | COMBO | `2x`; opções `4/3x`, `1.5x`, `2x`, `3x`, `4x` conforme SDK |
| `sharpening` | FLOAT | `0.4`, intervalo 0–1, passo 0.05 |
| `gpu_device` | INT | 0; validar GPU disponível e compatível |
| `chunk_size` | INT | 1; agrupamento Python, não implica batch nativo |
| `release_vram` | BOOLEAN | true; liberar recursos próprios ao concluir |
| `dimension_policy` | COMBO | `strict`; opção `pad_crop` somente após implementação e validação |

Saída única: `IMAGE`. O nó deve funcionar sem `Load Upscale Model` e sem checkpoint `.pth`. Não registre um socket `UPSCALE_MODEL` fictício.

### 6.2 Maxine Super Resolution — prioridade de qualidade (obrigatório)

Mesma interface principal, sem `sharpening` caso não seja exposto pela feature. Incluir `mode` com valores `quality` (modo 1) e `artifact_reduction` (modo 0), desde que confirmados pelos headers/documentação da versão. Padrão sugerido: `quality`, escala 2x e chunk 1. Rejeite escalas/resoluções fora dos limites documentados e detectados.

### 6.3 Maxine Artifact Reduction — recurso opcional

Entrada `IMAGE` e saída `IMAGE` de dimensões iguais. Só implementar e registrar como utilizável se a feature independente for suportada pelo runtime instalado. Exponha apenas parâmetros realmente existentes. Não emule o recurso silenciosamente com blur, interpolação ou filtros de terceiros. Se indisponível, documente a limitação e mantenha os dois nós principais funcionais.

### 6.4 Registro no ComfyUI

Use API V1 (`INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`) para o MVP ou V3 se a versão local justificar. A API V1 continua documentada. O import do pacote não deve carregar a DLL nem reservar VRAM; a ausência do SDK deve produzir mensagem útil ao executar, sem derrubar a inicialização do ComfyUI. O nome registrado deve aparecer em `/object_info`.

## 7. Backend nativo e fluxo de processamento

### Contrato C ABI sugerido

Os nomes abaixo pertencem à ponte que será criada, não à API NVIDIA:

```c
// Interface conceitual a implementar e versionar no header próprio.
// Usar tipos de largura fixa, handles opacos, stride explícito,
// convenção de chamada consistente e códigos de erro documentados.
maxine_get_abi_version(...);
maxine_get_capabilities(...);
maxine_create_session(...);
maxine_process_frame(...);
maxine_destroy_session(...);
maxine_get_last_error(...);
```

Defina assinaturas reais depois de inspecionar os headers NVIDIA. No Python, declare `argtypes`/`restype` para todas as funções. Use buffers fornecidos pelo chamador ou uma função explícita de liberação pelo mesmo alocador. Nunca deixe exceções C++ atravessarem a ABI; converta-as em status e mensagens. Use RAII para efeitos, buffers, streams e demais recursos. Proteja handles de chamadas concorrentes quando necessário.

### Sequência de execução

1. Validar tensor, parâmetros, dimensões e disponibilidade da feature; estimar memória antes de alocar.
2. Selecionar a GPU de maneira coerente no PyTorch e no SDK. Confirmar device e stream.
3. Carregar runtime/feature de versão compatível com caminhos absolutos configurados; limitar busca de DLLs a diretórios autorizados, usando mecanismo seguro como `os.add_dll_directory` quando aplicável. Não depender de DLLs encontradas no diretório corrente.
4. Criar efeito, configurar entradas, saídas, parâmetros, modelo e stream; carregar o efeito conforme o ciclo de vida descrito na API real. Consultar o código de retorno de cada chamada.
5. Processar frames na ordem original, reutilizando sessão e buffers. Quando o SDK exigir estados temporais, inicializá-los e mantê-los dentro da sequência; reiniciar entre cenas/lotes independentes conforme documentação. Não tratar um lote de imagens independentes como uma sequência temporal sem que isso seja explicitamente definido.
6. Sincronizar antes de ler a saída, converter para RGB normalizado e retornar `IMAGE`. Atualizar progresso no ComfyUI e verificar cancelamento entre frames/chunks pela API disponível.
7. Liberar recursos próprios em `finally`/RAII, inclusive em erro, OOM ou cancelamento. Não resetar o contexto CUDA global nem desalocar memória pertencente ao PyTorch.

### Conversão de formatos e qualidade

- Entrada padrão: `torch.Tensor` float `[B,H,W,3]`, RGB, valores de 0 a 1. Validar canais, dimensões, valores finitos, dtype, strides e device. Não modificar a entrada in-place.
- Upscale: converter RGB para RGBA intercalado uint8 (alpha opaco) com quantização arredondada e documentada; usar stride e ordem de canais corretos. Remover alpha na saída.
- Super Resolution: converter para BGR planar float32. Confirmar a faixa numérica esperada pelo efeito nos headers/exemplos (não presumir que seja idêntica à do ComfyUI). Fazer a transformação inversa na saída.
- Usar funções de conversão/transferência oficiais (`NvCVImage` e equivalentes da versão) quando apropriado. Não aplicar correção gamma, HDR ou conversão YUV sem necessidade documentada. Evitar dupla quantização.
- Testar barras de cores RGB, cinzas, preto/branco, gradientes, bordas, texto, desenhos com linhas finas e cores saturadas para detectar troca de canais, clipping, halos ou alteração de brilho.
- Resultado float32 contíguo e RGB, shape `[B,Hout,Wout,3]`, range válido. Retornar no device explicitamente documentado (CPU no MVP, salvo justificativa). Não alterar áudio, FPS ou quantidade de frames; o nó não recebe metadados de vídeo nem faz lip-sync ou interpolação.

### Dimensões e proporção

Use multiplicadores racionais (4/3, 3/2, 2/1, 3/1, 4/1), nunca arredonde largura e altura independentemente e envie uma proporção inválida ao SDK. Em `strict`, rejeite dimensões não divisíveis pelo denominador ou não suportadas e informe a alternativa válida. Em `pad_crop`, se desenvolvido, aplique padding mínimo validado, execute o SDK e recorte com transformação determinística, informando a política de arredondamento e possíveis diferenças de borda. Não estique a imagem para 16:9.

Exemplos de testes de geometria: 480×848 (2x -> 960×1696), 432×768 (2x -> 864×1536; 1,5x -> 648×1152), 768×432 e 512×512. Verifique em particular se as dimensões retrato são aceitas pelo SDK local. Se não forem, rejeite com diagnóstico; rotação/padding só após validar qualidade e geometria. Não invente suporte universal a 9:16.

## 8. Gestão de VRAM, RAM e desempenho

Priorize o processamento de um frame de cada vez na GPU, mantendo a sessão carregada durante a execução. Use `chunk_size` como limite de trabalho temporário; só utilize batch nativo quando a feature e o runtime suportarem. Não carregue todos os frames na GPU simultaneamente. Pré-aloque a saída CPU quando viável, evitando listas de cópias e concatenações repetidas.

- `release_vram=true`: destruir sessão, buffers e streams pertencentes ao backend ao término. Se o runtime retiver cache ou contexto, medir e documentar; não prometer VRAM zerada. Na primeira versão, a sessão pode sempre ser encerrada por segurança; nesse caso não exponha uma opção de retenção que não funcione. Se houver cache entre execuções, limitar por dispositivo/configuração, oferecer descarte explícito e invalidar quando necessário.
- Não descarregar modelos de Wan, MiniMax ou outros nós por padrão. Se houver necessidade de liberar modelos do ComfyUI, implementar uma opção separada, desativada por padrão e baseada nas APIs presentes na versão local; informar efeitos sobre tempo de recarga. Não confundir `torch.cuda.empty_cache()` com liberação de tensores ativos ou de alocações do SDK.
- Estimar RAM de saída: `B × Hout × Wout × 3 × 4` bytes para float32. Exemplo: 128 frames em 960×1696 consomem cerca de 2,33 GiB somente na saída. Um lote `IMAGE` ainda precisa existir por inteiro para o nó seguinte; chunking reduz memória temporária, não elimina o custo do tensor de saída.
- Em OOM, liberar recursos próprios, informar dispositivo, tamanho de lote, dimensões e opções de redução. Pode tentar novamente com chunk menor se a estratégia realmente reduzir a memória; nunca repetir indefinidamente ou substituir o algoritmo silenciosamente. Caso um único frame não caiba, reportar isso.
- Evitar vazamentos, reprocessamento desnecessário, transferências CPU/GPU repetidas e inicialização do modelo a cada frame. Medir separadamente o custo de transferências, inicialização e inferência.
- Não implementar tile upscale como padrão: pode produzir emendas e afetar o contexto espacial/temporal. Só incluir após comparação e testes de bordas.
- Respeitar cache de execução do ComfyUI. O benchmark deve forçar uma execução real, sem medir apenas um retorno de cache do grafo.

## 9. Instalação e distribuição

Crie scripts PowerShell com argumentos explícitos como `-ComfyRoot`, `-PythonExe`, `-SdkRoot` e `-Configuration Release` (nomes propostos). Deve ser possível diagnosticar e compilar sem instalar globalmente. Exemplo de comandos para documentar após a implementação:

```powershell
# Exemplos: substituir pelos caminhos reais detectados.
& 'D:\ComfyUI_windows_portable\python_embeded\python.exe' .\scripts\diagnose.py
.\scripts\build.ps1 -SdkRoot 'D:\SDKs\Maxine' -Configuration Release
.\scripts\install.ps1 -ComfyRoot 'D:\ComfyUI_windows_portable\ComfyUI'
```

- Confirme que os scripts existem e correspondem aos comandos publicados. Não apresente exemplos como executados se não foram.
- Use MSVC x64 e CMake com as versões exigidas pela distribuição instalada. Não escolha versões arbitrárias de TensorRT ou CUDA para substituir as do SDK.
- Dependências Python mínimas; reutilize PyTorch do ComfyUI. Não inclua `torch` como dependência que force reinstalação no Portable. Instale com o executável Python real da aplicação, somente quando necessário e autorizado.
- `config.example.json` sem dados sensíveis, com configuração de caminho do SDK e localização do backend. Prefira `MAXINE_SDK_ROOT` ou configuração local explícita, sem exigir alteração global do PATH. Preserve arquivos locais durante atualizações.
- SDK/feature: siga o instalador oficial da versão correspondente (NGC na documentação atual, redistributable nas versões anteriores); selecione apenas recursos necessários. Não baixe por espelhos de terceiros.
- Documente instalação manual, Portable, compilação, diagnóstico, reinício, atualização e remoção. Remover a extensão não deve afetar outros nós ou o SDK instalado por outros aplicativos.
- Se publicar no GitHub ou ComfyUI Registry, inclua licença para o código próprio, atribuições e requisitos NVIDIA. Não incorpore pesos, runtimes ou marcas sem autorização aplicável.

## 10. Workflows de demonstração

Entregue arquivos JSON válidos, exportados ou validados na versão local do ComfyUI; não invente IDs de nós ou formatos de grafo. Inclua pelo menos:

### Imagem individual

```text
Load Image -> Maxine Upscale -> Preview Image / Save Image
```

### Frames de vídeo

```text
Load Video (nó instalado) ou VAE Decode -> IMAGE
    -> Maxine Super Resolution -> IMAGE
    -> Video Combine (nó instalado)
```

Caso o VideoHelperSuite não esteja instalado, use uma demonstração com lote de imagens e `Save Image` que não dependa de extensões adicionais. Documente como conectar o nó de montagem do usuário. O áudio pode seguir diretamente para o nó de montagem, sem passar pelo Maxine. Conserve o FPS original no nó de saída.

### Substituição do Real-ESRGAN

O workflow convencional usa `Load Upscale Model` e `Image Upscale with Model`. Desconecte ambos e ligue a saída de imagem ao novo nó Maxine. O restante do grafo não precisa ser alterado, salvo configuração da escala de saída, resolução e gestão de memória. Não apague o Real-ESRGAN; mantenha-o para comparação e fallback manual.

## 11. Testes obrigatórios e benchmark

### Testes unitários (sem GPU)

- Registro dos nós, import sem SDK, validação de parâmetros e retorno de tupla `IMAGE`.
- Conversão RGB/RGBA/BGR planar, quantização, stride, dimensões e proporção exata.
- Imagens unitárias, lote, tensor não contíguo e parâmetros inválidos.
- Mock explícito da ponte: chamadas, tratamento de erros, fechamento em `finally`, ordem de frames e cancelamento. Marcar como mock; nunca contar como prova de inferência NVIDIA.

### Testes reais (GPU NVIDIA)

- Executar primeiro o sample oficial da versão instalada com entrada conhecida; salvar log e saída.
- Rodar a ponte e o nó com GPU real, verificar que a feature foi carregada e executada de fato. Não usar interpolação PyTorch/OpenCV como fallback oculto.
- Testar imagem única, 16/32 frames, uma cena real de 5 s, uma de 8 s e execução repetida pelo menos 3 vezes. Registrar FPS efetivo e contagem de frames; não deduzir a quantidade a partir da duração sem saber o FPS.
- Testar retrato e paisagem, 2x, demais escalas suportadas, resolução inválida, SDK ausente, erro de GPU e recuperação de memória. Confirmar que o ComfyUI continua funcionando após o teste.
- Testar sequências de movimento, câmera, rostos, bordas, texto, fundos e personagens 2D/3D. Comparar cintilação, alterações faciais, contornos, halos e cores quadro a quadro. Usar os mesmos frames originais para todos os métodos.

### Comparação justa com Real-ESRGAN

Use exatamente o mesmo lote, GPU, resolução final, formato de saída e versão/configuração registrada do Real-ESRGAN. Se um checkpoint só oferecer 4x, compare em 4x ou declare explicitamente o redimensionamento extra usado para obter 2x. Para os testes de upscale, não incluir tempo de geração do Wan/MiniMax nem codificação de vídeo; medir esses tempos separadamente se desejar avaliar o workflow inteiro.

Executar aquecimento (quando aplicável), medir cold start separadamente, repetir pelo menos 3 vezes e reportar mediana e variação. Sincronizar GPU ao medir. Evitar outras cargas simultâneas e distinguir memória ocupada pelo processo total e pelo PyTorch, pois o SDK possui alocações externas ao PyTorch. Usar NVML/nvidia-smi ou ferramenta equivalente, indicando intervalo de amostragem e limitação do pico estimado.

| Métrica | Real-ESRGAN | Maxine Upscale | Maxine Super Resolution |
|---|---|---|---|
| Resolução / número de frames | Medir | Medir | Medir |
| Inicialização fria (s) | Medir | Medir | Medir |
| Tempo total de upscale (s) | Medir | Medir | Medir |
| Frames por segundo | Medir | Medir | Medir |
| VRAM antes / pico / depois | Medir | Medir | Medir |
| RAM antes / pico / depois | Medir | Medir | Medir |
| Avaliação visual e temporal | Avaliar | Avaliar | Avaliar |

Fórmulas para `scripts/benchmark.py`:

```text
FPS = frames_processados / tempo_segundos
speedup = tempo_realesrgan / tempo_maxine
ganho_de_velocidade_pct = (speedup - 1) * 100
economia_de_tempo_pct = (1 - tempo_maxine / tempo_realesrgan) * 100
```

Gerar CSV/JSON com dados brutos e resumo Markdown. Não confundir ganho de velocidade com redução de tempo. Métricas PSNR/SSIM só quando houver referência de alta resolução adequada; qualidade de desenho e estabilidade temporal também exigem inspeção visual. Meta de produto: ser mais rápido que o Real-ESRGAN mantendo qualidade aceitável para animações; não há percentual mínimo comprovado antecipadamente. Se não for mais rápido, documentar os gargalos e preservar os resultados reais.

## 12. Ordem de implementação e critérios de entrega

Trabalhe por etapas, salvando progresso em `docs/STATUS.md` e fazendo commits locais se o projeto usar Git. Cada etapa deve terminar com testes, evidências e uma lista de pendências reais.

- [ ] **Etapa 1 — Diagnóstico:** localizar o ambiente, identificar versão do SDK, verificar requisitos e instalar somente dependências autorizadas.
- [ ] **Etapa 2 — Prova de conceito:** compilar e executar sample oficial, confirmar Upscale em imagem real.
- [ ] **Etapa 3 — Backend MVP:** implementar bridge C++/ctypes, conversões de formatos, erros, recursos e teste real de frame.
- [ ] **Etapa 4 — Custom Node:** registrar Maxine Upscale, testar dentro do ComfyUI com `Load Image -> Maxine Upscale -> Save Image`.
- [ ] **Etapa 5 — Vídeo:** suportar lotes de frames, progresso, cancelamento, proporções e controle de memória. Validar cenas curtas e ordem dos frames.
- [ ] **Etapa 6 — Super Resolution:** implementar e testar a feature real; adicionar Artifact Reduction somente se disponível no SDK selecionado.
- [ ] **Etapa 7 — Benchmark:** comparar com Real-ESRGAN nas mesmas condições; identificar e otimizar gargalos mensurados.
- [ ] **Etapa 8 — Empacotamento:** entregar scripts, README, workflows, testes, matriz de compatibilidade, instruções de remoção e relatório final.

### Critérios de aceitação obrigatórios

1. A extensão aparece no menu `NVIDIA Maxine` e em `/object_info` sem alterar o núcleo do ComfyUI.
2. O nó recebe e devolve `IMAGE` conforme o contrato; pode ser inserido em workflows distintos, respeitadas as limitações da feature e da resolução.
3. Há evidência de inferência real do Maxine no Upscale e no Super Resolution (ou bloqueio explícito de feature indisponível, sem simulação disfarçada).
4. O resultado preserva proporções, ordem e número de frames; testes de canal e faixa passam.
5. Não há falha de import quando o SDK está ausente, nem encerramento indevido do ComfyUI em erros recuperáveis.
6. Recursos próprios são encerrados com segurança; medições repetidas não mostram crescimento inexplicado de memória. Limitações de cache/contexto são documentadas.
7. Benchmark e workflows são reproduzíveis, com versões, parâmetros e evidências. Não declarar suporte a GPU, versão ou recurso não testado.
8. Instalação é reversível e não altera outros nós ou dependências globais sem consentimento.

## 13. Instrução final ao agente

Comece pelo diagnóstico e pelas fontes oficiais; depois implemente a primeira versão funcional. Não pare após criar a estrutura das pastas. Não invente APIs ou resultados de teste. Se houver bloqueio por ausência de GPU, SDK, credencial ou permissão, conclua as partes independentes, marque claramente o que não foi validado e forneça o comando ou ação específica necessária para retomar. Não contorne licenciamento nem restrições de segurança.

Ao concluir, entregue: localização dos arquivos, resumo dos nós funcionais, instruções de instalação/uso, resultados reais dos testes, benchmark (se executado), limitações e próximos passos. Distinga código compilado, testes unitários, inferência real e integração completa no ComfyUI.

## 14. Prompt de inicialização para o OpenCode

Copie o texto abaixo para o OpenCode depois de colocar este arquivo na pasta de desenvolvimento:

> Leia integralmente o arquivo `INSTRUCOES-COMFYUI-MAXINE-UPSCALER.md` e use-o como especificação principal do projeto. Desenvolva uma extensão independente e reutilizável do ComfyUI que utilize o NVIDIA Maxine VFX SDK para upscale de imagens e frames de vídeo. Comece detectando meu ambiente Windows, GPU, instalação do ComfyUI e versão do SDK; consulte os repositórios e a documentação oficial referenciados. Implemente e valide primeiro o Maxine Upscale e depois o Super Resolution, com interface IMAGE para IMAGE, processamento de lotes, gestão segura de memória e benchmark contra Real-ESRGAN. Implemente Artifact Reduction apenas se suportado pela versão instalada. Não modifique o núcleo do ComfyUI, outros custom nodes, drivers ou configurações do Windows. Respeite as permissões concedidas e solicite aprovação para instalações externas. Trabalhe por etapas, escreva código real, execute os testes possíveis e registre os resultados e bloqueios sem inventar evidências.
