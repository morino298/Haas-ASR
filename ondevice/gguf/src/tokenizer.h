// Token ids to text, as NeMo writes a BPE transcript.
#pragma once

#include <string>
#include <vector>

#include "model.h"

std::string detokenize(const Model &model, const std::vector<int> &ids);
