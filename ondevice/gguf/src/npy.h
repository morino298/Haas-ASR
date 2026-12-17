// Minimal .npy writer for --dump (float32 or int32, C order), to compare with numpy.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

void write_npy(const std::string &path, const float *data, const std::vector<size_t> &shape);
void write_npy(const std::string &path, const int *data, const std::vector<size_t> &shape);
