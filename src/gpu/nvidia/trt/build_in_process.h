// La construction d'un moteur TensorRT dans le processus du lecteur, à la place de trtexec (a-faire-1-0,
// point 2 : barre fidèle). Mêmes arguments (prepare/trt_build_args.h), mêmes lignes que trtexec pour ce que
// le constructeur lit (« &&&& RUNNING … [TensorRT vNNNN] », « Selected Device: », « [E] », « Engine built
// in », « &&&& PASSED » ou « &&&& FAILED ») ; en plus, chaque étape du moniteur de progression de TensorRT
// (IProgressMonitor) en « &&&& PROGRESS 0.4321 <phase> », que prepare::TrtexecProgress traduit en barre.
// L'arrêt demandé (stop) et le délai passent par le moniteur, qui fait abandonner TensorRT.
#pragma once

#include <expected>
#include <stop_token>

#include "core/types.h"
#include "prepare/process.h"

namespace kirari::gpu::cuda {

std::expected<prepare::ProcessExit, Refusal> build_in_process(const prepare::ProcessSpec& spec,
                                                              const prepare::LineSink& on_line,
                                                              const std::stop_token& stop);

}  // namespace kirari::gpu::cuda
