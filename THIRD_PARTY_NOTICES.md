# Third-party notices

## Cyberminer (eco v2 operand layout, `--operands eco2`)

`--operands eco2` uses the eco v2 operand layout from Cyberminer, independently implemented.
The layout follows the one Cyberminer published (github.com/CyberHighPing/Cyberminer @ e2963d4,
`src/job_generator.cuh`, `analytic_raw_byte` / `fill_ablation_block`); it was implemented in our
own code in `crates/fp8-protocol/src/eco.rs` (`eco2_elem`) and the kernel library
(`fp8_eco2_*`), and no Cyberminer code was copied. Cyberminer's MIT License notice is kept
below as a courtesy:

    MIT License
    
    Copyright (c) 2026 Cyberminer contributors
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
