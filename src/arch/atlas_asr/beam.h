// arch/atlas_asr/beam.h - reference-compatible beam decode + CTC rescoring.
#pragma once

#include "atlas_asr.h"

namespace transcribe::atlas_asr {

transcribe_status decode_aed_beam(AtlasAsrSession * cc, AtlasAsrModel * cm, int t40, int lang_id,
                                  int max_tokens, int beam_size, float ctc_weight);

}  // namespace transcribe::atlas_as
