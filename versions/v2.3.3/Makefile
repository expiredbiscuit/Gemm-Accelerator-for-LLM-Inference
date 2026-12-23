# Makefile — verify and build YOUR GEMM kernel (src/kernel.cpp).
#
#   make csim      C simulation of src/kernel_tb.cpp (all 9 graded cases)
#   make csynth    HLS synthesis -> build/hls/gemm.xo  (+ report: II, timing, resources)
#   make cosim     RTL co-simulation on tiny shapes (runs csynth first if needed)
#   make hw_emu    emulation bitstream -> build/hw_emu/gemm.xclbin   (~5 min)
#   make hw        hardware bitstream  -> build/hw/gemm.xclbin       (~1 h)
#   make submit    upload build/hw/gemm.xclbin to the grader (needs HW_TOKEN)
#   make clean
#
# On RCE never run these on the login node: quick steps in `sinteractive -c 8 -A cs2401`, long ones via ./slurm.sh <target> (see README).

SHELL  := /bin/bash
ENV    := source $(CURDIR)/env.sh >/dev/null;
BUILD  := build
HLS    := $(BUILD)/hls
XO     := $(HLS)/gemm.xo
REPORT := $(HLS)/hls/syn/report/gemm_csynth.rpt
# hw link only: one implementation run with the Performance_Explore strategy (v++ multi-strategy
# mode keeps the first run that qualifies, not the best, so it gained nothing)
HW_LINK_OPTS := --vivado.prop run.impl_1.STRATEGY=Performance_Explore
# Each port on its own HBM pseudo-channel (default puts A, B and C all on HBM[0], so N=32's C
# writes and every B load compete with the A stream). The host must allocate each buffer in its
# port's bank (XRT's kernel.group_id); if it does not, the run fails.
HW_LINK_OPTS += --connectivity.sp gemm_1.A:HBM[0] --connectivity.sp gemm_1.B:HBM[1] --connectivity.sp gemm_1.C:HBM[2]

.PHONY: csim csynth cosim hw_emu hw submit clean

csim:
	$(ENV) vitis-run --mode hls --csim --config hls_config.cfg --work_dir $(HLS)

csynth: $(XO)
$(XO): src/kernel.cpp hls_config.cfg
	$(ENV) v++ -c --mode hls --config hls_config.cfg --work_dir $(HLS)
	@echo "csynth report: $(REPORT)"

cosim: $(XO)
	$(ENV) vitis-run --mode hls --cosim --config hls_config.cfg --work_dir $(HLS)

hw_emu: $(BUILD)/hw_emu/gemm.xclbin
hw:     $(BUILD)/hw/gemm.xclbin
$(BUILD)/%/gemm.xclbin: $(XO)
	mkdir -p $(BUILD)/$*
	$(ENV) cd $(BUILD)/$* && v++ -l -t $* --platform $$PLATFORM $(if $(filter hw,$*),$(HW_LINK_OPTS)) $(CURDIR)/$(XO) -o gemm.xclbin
	@echo "bitstream: $@"

submit:
	bash scripts/hw-submit.sh $(BUILD)/hw/gemm.xclbin

clean:
	rm -rf $(BUILD) _x .Xil *.log *.jou
