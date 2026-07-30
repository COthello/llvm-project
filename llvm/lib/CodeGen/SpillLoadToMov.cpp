//===- SpillLoadToMov.cpp - Forward values across spill slots ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replace a reload with a register copy when the physical register stored to
// the same stack slot still contains the stored value. The spill is retained
// because it may be observed by another basic block or a later reload.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <iterator>

using namespace llvm;

#define DEBUG_TYPE "spill-load-to-mov"

STATISTIC(NumReloadsForwarded,
          "Number of stack reloads replaced with register copies");

namespace {

class SpillLoadToMov : public MachineFunctionPass {
public:
  static char ID;

  SpillLoadToMov() : MachineFunctionPass(ID) {
    initializeSpillLoadToMovPass(*PassRegistry::getPassRegistry());
  }

  StringRef getPassName() const override {
    return "Spill Load to Register Copy";
  }

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

private:
  struct AvailableSpill {
    MachineInstr *Store;
    Register Reg;
  };

  bool optimizeBlock(MachineBasicBlock &MBB);
  bool isSafeStackAccess(const MachineInstr &MI) const;
  bool isRegisterUnmodified(Register Reg,
                            MachineBasicBlock::const_iterator From,
                            MachineBasicBlock::const_iterator To) const;

  const TargetInstrInfo *TII = nullptr;
  const TargetRegisterInfo *TRI = nullptr;
  MachineRegisterInfo *MRI = nullptr;
};

} // end anonymous namespace

char SpillLoadToMov::ID = 0;

INITIALIZE_PASS(SpillLoadToMov, DEBUG_TYPE,
                "Forward values from spills to reloads", false, false)

bool SpillLoadToMov::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;

  TII = MF.getSubtarget().getInstrInfo();
  TRI = MF.getSubtarget().getRegisterInfo();
  MRI = &MF.getRegInfo();

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF)
    Changed |= optimizeBlock(MBB);
  return Changed;
}

bool SpillLoadToMov::isSafeStackAccess(const MachineInstr &MI) const {
  return !MI.isBundledWithPred() && !MI.isBundledWithSucc() &&
         !TII->isPredicated(MI) && MI.getNumImplicitOperands() == 0 &&
         !MI.getFlag(MachineInstr::FrameSetup) &&
         !MI.getFlag(MachineInstr::FrameDestroy);
}

bool SpillLoadToMov::isRegisterUnmodified(
    Register Reg, MachineBasicBlock::const_iterator From,
    MachineBasicBlock::const_iterator To) const {
  for (auto It = std::next(From); It != To; ++It)
    if (It->modifiesRegister(Reg, TRI))
      return false;
  return true;
}

bool SpillLoadToMov::optimizeBlock(MachineBasicBlock &MBB) {
  DenseMap<int, AvailableSpill> AvailableSpills;
  bool Changed = false;

  for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
    int FrameIndex;
    Register StoredReg = TII->isStoreToStackSlot(MI, FrameIndex);
    if (StoredReg) {
      if (StoredReg.isPhysical() && isSafeStackAccess(MI))
        AvailableSpills[FrameIndex] = {&MI, StoredReg};
      else
        AvailableSpills.erase(FrameIndex);
      continue;
    }

    Register LoadedReg = TII->isLoadFromStackSlot(MI, FrameIndex);
    if (LoadedReg) {
      auto Spill = AvailableSpills.find(FrameIndex);
      if (Spill == AvailableSpills.end() || !LoadedReg.isPhysical() ||
          !isSafeStackAccess(MI))
        continue;

      MachineInstr *Store = Spill->second.Store;
      Register StoredReg = Spill->second.Reg;
      if (StoredReg != LoadedReg &&
          (TRI->regsOverlap(StoredReg, LoadedReg) ||
           !TRI->getCommonMinimalPhysRegClass(StoredReg, LoadedReg)))
        continue;
      if (!isRegisterUnmodified(StoredReg,
                                MachineBasicBlock::const_iterator(Store),
                                MachineBasicBlock::const_iterator(MI)))
        continue;

      LLVM_DEBUG(dbgs() << "Forwarding " << printReg(StoredReg, TRI) << " from "
                        << *Store << "  into " << MI);

      if (StoredReg != LoadedReg) {
        RegState DefFlags = RegState::Define;
        if (MI.registerDefIsDead(LoadedReg, TRI))
          DefFlags |= RegState::Dead;
        BuildMI(MBB, MI, MI.getDebugLoc(), TII->get(TargetOpcode::COPY))
            .addReg(LoadedReg, DefFlags)
            .addReg(StoredReg);
      }

      MRI->clearKillFlags(StoredReg);
      MI.eraseFromParent();
      ++NumReloadsForwarded;
      Changed = true;
      continue;
    }

    // A store that cannot be identified as a direct frame-index store may
    // alias any tracked stack slot. Calls and unmodelled side effects are
    // covered by mayStore().
    if (MI.mayStore() || MI.hasUnmodeledSideEffects())
      AvailableSpills.clear();
  }

  return Changed;
}

FunctionPass *llvm::createSpillLoadToMovPass() { return new SpillLoadToMov(); }
