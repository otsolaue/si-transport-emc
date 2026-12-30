# si-transport-emc
#
#   make          GPU build for Roihu GH200 (run on the roihu-gpu login node after: module load gcc cuda)
#   make cpu      CPU-only build of the reference (any machine with g++)
#   make emc_tree GPU build with the shared-memory tree reduction and the 64-register cap
#                 (WP4 comparison; true v0 = add -DSTEP_UNBOUNDED, see bench_wp4.sh, which builds all variants)
#   make clean

NVCC        = nvcc
NVCC_FLAGS  = -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -Xcompiler -mcpu=grace
LD_FLAGS    =
EXE         = emc
OBJ         = main.o support.o

CXX         = g++
CXX_FLAGS   = -O3 -std=c++17 -Wall -DCPU_ONLY -x c++

default: $(EXE)

main.o: main.cu kernel.cu physics.h support.h
	$(NVCC) -c -o $@ main.cu $(NVCC_FLAGS)

support.o: support.cu physics.h support.h
	$(NVCC) -c -o $@ support.cu $(NVCC_FLAGS)

$(EXE): $(OBJ)
	$(NVCC) $(OBJ) -o $(EXE) $(NVCC_FLAGS) $(LD_FLAGS)

cpu: main.cu support.cu physics.h support.h
	$(CXX) $(CXX_FLAGS) -o emc_cpu main.cu support.cu

# WP4 A/B: v0's shared-memory tree reduction instead of the warp shuffle
emc_tree: main.cu kernel.cu support.cu physics.h support.h
	$(NVCC) -DREDUCE_TREE -o $@ main.cu support.cu $(NVCC_FLAGS) $(LD_FLAGS)

clean:
	rm -f *.o $(EXE) emc_tree emc_cpu emc_*.out

.PHONY: default cpu clean
