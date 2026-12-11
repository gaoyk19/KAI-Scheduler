// Copyright 2026 NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

package node_info

import (
	"fmt"
	"testing"

	"github.com/kai-scheduler/KAI-scheduler/pkg/scheduler/api/pod_info"
	"github.com/kai-scheduler/KAI-scheduler/pkg/scheduler/api/resource_info"
)

type sharedGPUCapacityBenchmarkCase struct {
	name          string
	wholeGPUs     int
	sharedGPUs    int
	fittingGPUs   int
	requestedGPUs int64
	want          bool
}

var sharedGPUCapacityBenchmarkCases = []sharedGPUCapacityBenchmarkCase{
	{name: "8gpu/whole-satisfies", wholeGPUs: 4, sharedGPUs: 4, fittingGPUs: 4, requestedGPUs: 4, want: true},
	{name: "8gpu/mixed-satisfies", wholeGPUs: 3, sharedGPUs: 5, fittingGPUs: 5, requestedGPUs: 4, want: true},
	{name: "8gpu/partial-matches", wholeGPUs: 3, sharedGPUs: 5, fittingGPUs: 2, requestedGPUs: 4, want: true},
}

var sharedGPUCapacityBenchmarkResult bool

func BenchmarkSharedGPUCapacity(b *testing.B) {
	for _, tc := range sharedGPUCapacityBenchmarkCases {
		b.Run(tc.name, func(b *testing.B) {
			ni, task := setupSharedGPUCapacityBenchmark(tc)
			if got := ni.isTaskAllocatableOnNonAllocatedResources(task, ni.IdleVector); got != tc.want {
				b.Fatalf("capacity check = %v, want %v", got, tc.want)
			}
			b.ReportAllocs()

			// Keep setup and correctness checks outside the timed loop.
			var result bool
			for b.Loop() {
				result = ni.isTaskAllocatableOnNonAllocatedResources(task, ni.IdleVector)
			}
			sharedGPUCapacityBenchmarkResult = result
		})
	}
}

func setupSharedGPUCapacityBenchmark(tc sharedGPUCapacityBenchmarkCase) (*NodeInfo, *pod_info.PodInfo) {
	vectorMap := resource_info.NewResourceVectorMap()
	ni := &NodeInfo{
		VectorMap:              vectorMap,
		AllocatableVector:      resource_info.NewResourceVector(vectorMap),
		IdleVector:             resource_info.NewResourceVector(vectorMap),
		MemoryOfEveryGpuOnNode: 100,
		GpuSharingNodeInfo: GpuSharingNodeInfo{
			UsedSharedGPUsMemory:      make(map[string]int64, tc.sharedGPUs),
			AllocatedSharedGPUsMemory: make(map[string]int64, tc.sharedGPUs),
		},
	}
	// Non-zero allocatable dimensions avoid unrelated DRA cache lookups.
	ni.AllocatableVector.Set(resource_info.CPUIndex, 8000)
	ni.AllocatableVector.Set(resource_info.MemoryIndex, 16000)
	ni.AllocatableVector.Set(resource_info.PodsIndex, 100)
	ni.AllocatableVector.Set(resource_info.GPUIndex, float64(tc.wholeGPUs+tc.sharedGPUs))
	ni.IdleVector.Set(resource_info.CPUIndex, 8000)
	ni.IdleVector.Set(resource_info.MemoryIndex, 16000)
	ni.IdleVector.Set(resource_info.PodsIndex, 100)
	ni.IdleVector.Set(resource_info.GPUIndex, float64(tc.wholeGPUs))
	for i := range tc.sharedGPUs {
		group := fmt.Sprintf("gpu-%d", i)
		usedMemory := int64(75)
		if i < tc.fittingGPUs {
			usedMemory = 25
		}
		ni.UsedSharedGPUsMemory[group] = usedMemory
		ni.AllocatedSharedGPUsMemory[group] = usedMemory
	}
	task := &pod_info.PodInfo{
		ResourceRequestType: pod_info.RequestTypeFraction,
		GpuRequirement:      *resource_info.NewGpuResourceRequirementWithMultiFraction(tc.requestedGPUs, 0.5, 0),
		ResReqVector:        resource_info.NewResourceVector(vectorMap),
	}
	task.ResReqVector.Set(resource_info.CPUIndex, 1000)
	task.ResReqVector.Set(resource_info.MemoryIndex, 1000)
	task.ResReqVector.Set(resource_info.PodsIndex, 1)
	return ni, task
}
