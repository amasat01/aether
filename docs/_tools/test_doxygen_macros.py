# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Checks that the Doxygen settings expand the macros that declare math functions."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest

import ref_index

DOXYFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Doxyfile.in")

MACRO_HEADER = """#pragma once
namespace aether::math {
/** @brief Absolute value. */
AETHER_MATH_UNARY(abs, fabsf, ::fabs, std::abs(x))
/** @brief Larger of two values. */
template<class T> T maximum(T a, T b);
/** @brief Power by an integer. */
AETHER_MATH_BINARY_BAND(pow, pow)
}
"""


@unittest.skipUnless(shutil.which("doxygen"), "doxygen is not installed")
class MacroDeclaredFunctionTest(unittest.TestCase):
    def test_function_made_by_a_math_macro_keeps_its_own_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "src")
            os.makedirs(source)
            with open(os.path.join(source, "math.h"), "w", encoding="utf-8") as out:
                out.write(MACRO_HEADER)
            with open(DOXYFILE, encoding="utf-8") as template:
                text = template.read()
            text = re.sub(r"(?m)^INPUT .*$", "INPUT = " + source, text)
            text = re.sub(
                r"(?m)^OUTPUT_DIRECTORY .*$", "OUTPUT_DIRECTORY = " + folder, text
            )
            text = re.sub(r"(?m)^EXCLUDE .*$", "", text)
            text = re.sub(r"(?m)^USE_MDFILE_AS_MAINPAGE .*$", "", text)
            config = os.path.join(folder, "Doxyfile")
            with open(config, "w", encoding="utf-8") as out:
                out.write(text)
            subprocess.run(["doxygen", config], check=True, cwd=folder)
            records, _ = ref_index.read_records(os.path.join(folder, "xml"), source)
        summaries = {record["name"]: record["summary"] for record in records}
        self.assertEqual(summaries["aether::math::abs"], "Absolute value.")
        self.assertEqual(summaries["aether::math::maximum"], "Larger of two values.")
        self.assertEqual(summaries["aether::math::pow"], "Power by an integer.")


if __name__ == "__main__":
    unittest.main()
