# Wait sanitizer

An *very* experimental static tool that checks that your assembly is free of statically detectable hazards.

It's still in the prototype phase, so expect crashes, wrong output etc.

## Build

```shell
git clone --branch wait-sanitizer --single-branch https://github.com/vporpo/llvm-project
cd llvm-project
cmake -B build -G Ninja -DLLVM_TARGETS_TO_BUILD='AMDGPU' llvm
cmake --build build --target=amdgpu-wait-sanitizer
```

## Usage

```shell
build/bin/amdgpu-wait-sanitizer <-mcpu=<TARGET> or -mtriple=<TRIPLE>> [<options>] <ASM>
```

For a complete list of command line flags:

```shell
build/bin/amdgpu-wait-sanitizer --help
```

Example:

```shell
build/bin/amdgpu-wait-sanitizer -mcpu=tahiti llvm/test/tools/amdgpu-wait-sanitizer/simple01.s
10a11
> 	s_waitcnt lgkmcnt(0)
```

For more examples please check out some of the lit tests in `llvm/test/tools/amdgpu-wait-sanitizer/`.


## Assembly syntax

The tool relies on LLVM's assembly parser, so it expects GNU-assembly syntax.

## Run tests

```shell
$ cmake --build <build> --target check-llvm-tools-amdgpu-wait-sanitizer
```


## Design

The tool uses MIR passes to collect missing waits and NOPs.
The idea is that the AMDGPU back-end is already handling these correctly, so by reusing the back-end passes we can avoid building these analyses tools from scratch and having to maintain them separately.

Internally the tool is designed as three distinct modules:

1. amdgpu-wait-sanitizer: The entry point and driver that invokes AsmToMIRLift to generate MIR and then the WaitAnalyzer to collect the missing instructions.

2. AsmToMIRLift: Responsible for lifting the assembly to MIR. This includes things like creating the MIR instructions, building the CFG and synthesizing new MemOperands. Given the complexity of the tool, it has its own binary `amdgpu-asm-to-mir-lift` which can be invoked in lit tests.

3. WaitAnalyzer: Saves the state before it runs the AMDGPU back-end passes, runs the passes and then collects the missing instructions and classifies them.
