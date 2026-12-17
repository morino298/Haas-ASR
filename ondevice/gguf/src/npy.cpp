#include "npy.h"

#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void write(const std::string &path, const char *descr, const void *data, size_t elsize,
           const std::vector<size_t> &shape) {
    std::string dims;
    size_t n = 1;
    for (size_t d : shape) {
        dims += std::to_string(d) + ", ";
        n *= d;
    }
    if (shape.size() > 1) dims.resize(dims.size() - 1);  // (3,) but (3, 4)
    std::string header = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    header.append(64 - (10 + header.size() + 1) % 64, ' ');  // magic + header + '\n' aligned to 64
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    const unsigned char len[2] = {(unsigned char)(header.size() & 0xFF), (unsigned char)(header.size() >> 8)};
    out.write("\x93NUMPY\x01\x00", 8);
    out.write((const char *)len, 2);
    out << header;
    out.write((const char *)data, (std::streamsize)(n * elsize));
}

}  // namespace

void write_npy(const std::string &path, const float *data, const std::vector<size_t> &shape) {
    write(path, "<f4", data, 4, shape);
}

void write_npy(const std::string &path, const int *data, const std::vector<size_t> &shape) {
    write(path, "<i4", data, 4, shape);
}
