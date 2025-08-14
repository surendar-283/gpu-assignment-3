#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <chrono>

using namespace std;

struct Edge 
{
    int s, d, w; 
    char t[8];
};

__global__ void fun1(Edge* edges, int E) 
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= E) return;
    Edge& e = edges[id];
    if (e.t[0] == 'g' && e.t[1] == 'r' && e.t[2] == 'e' && e.t[3] == 'e' && e.t[4] == 'n' && e.t[5] == '\0')  e.w *= 2;
    else if (e.t[0] == 't' && e.t[1] == 'r' && e.t[2] == 'a' && e.t[3] == 'f' && e.t[4] == 'f' && e.t[5] == 'i' && e.t[6] == 'c' && e.t[7] == '\0') e.w *= 5;
    else if (e.t[0] == 'd' && e.t[1] == 'e' && e.t[2] == 'p' && e.t[3] == 't' && e.t[4] == '\0') e.w *= 3;
}

__global__ void fun2(Edge* edges, volatile int* p, volatile unsigned long long* mn, int E) 
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= E) return;
    Edge e = edges[id];
    int x = e.s, y = e.d;
    while (x != p[x]) 
    {
        p[x] = p[p[x]];
        x = p[x];
    }
    while (y != p[y]) 
    {
        p[y] = p[p[y]];
        y = p[y];
    }
    if (x != y) 
    {
        unsigned long long val = ((unsigned long long)e.w << 32) | id;
        atomicMin((unsigned long long*)&mn[x], val);
        atomicMin((unsigned long long*)&mn[y], val);
    }
}

__global__ void fun3(Edge* edges, volatile int* p, volatile int* r, unsigned long long* mn, int V, volatile int* count, volatile int* tot) 
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= V) return;
    unsigned long long val = mn[id];
    if (val == 0xFFFFFFFFFFFFFFFF) return;
    int idx = static_cast<int>(val & 0xFFFFFFFF);
    Edge e = edges[idx];
    int wt = static_cast<int>(val >> 32);
    int x = e.s, y = e.d;
    while (x != p[x]) 
    {
        p[x] = p[p[x]];
        x = p[x];
    }
    while (y != p[y]) 
    {
        p[y] = p[p[y]];
        y = p[y];
    }
    if (x == y) return;
    int f = 0;
    if (x < y) 
    {
        if (atomicCAS((unsigned int*)&p[x], x, y) == x) 
        {
            atomicAdd((unsigned int*)tot, wt);
            atomicSub((unsigned int*)count, 1);
            f = 1;
        }
    } 
    else 
    {
        if (atomicCAS((unsigned int*)&p[y], y, x) == y) 
        {
            atomicAdd((unsigned int*)tot, wt);
            atomicSub((unsigned int*)count, 1);
            f = 1;
        }
    }

    if (f && (r[x] == r[y])) atomicAdd((unsigned int*)&r[x], 1);
}

int main(int argc, char **argv)
{
    // std::ifstream infile("input.txt");
    int V, E;
    cin >> V >> E;
    vector<Edge> edges(E);
    for (int i = 0; i < E; ++i) 
    {
        string type;
        cin >> edges[i].s >> edges[i].d >> edges[i].w >> type;
        strncpy(edges[i].t, type.c_str(), 7);
        edges[i].t[7] = '\0';
    }
    Edge* d_edges;
    int *dp, *dr, *dcount, *dtot;
    unsigned long long* dmn;
    cudaMalloc(&d_edges, E * sizeof(Edge));
    cudaMalloc(&dp, V * sizeof(int));
    cudaMalloc(&dr, V * sizeof(int));
    cudaMalloc(&dmn, V * sizeof(unsigned long long));
    cudaMalloc(&dcount, sizeof(int));
    cudaMalloc(&dtot, sizeof(int));
    vector<int> p_init(V);
    for (int i = 0; i < V; i++) p_init[i] = i;
    cudaMemcpy(dp, p_init.data(), V * sizeof(int), cudaMemcpyHostToDevice);
    vector<int> r(V, 0);
    cudaMemcpy(dr, r.data(), V * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_edges, edges.data(), E * sizeof(Edge), cudaMemcpyHostToDevice);
	int count = V;
	cudaMemcpy(dcount, &count, sizeof(int), cudaMemcpyHostToDevice);
	cudaMemset(dtot, 0, sizeof(int));
	dim3 gridEdges((E + 1023) / 1024);
	dim3 gridVertices((V + 1023) / 1024);
	auto start = chrono::high_resolution_clock::now();
	fun1<<<gridEdges, 1024>>>(d_edges, E);
	while (1) 
    {
	    cudaMemset(dmn, 0xFF, V * sizeof(unsigned long long));
	    fun2<<<gridEdges, 1024>>>(d_edges, dp, dmn, E);
	    fun3<<<gridVertices, 1024>>>(d_edges, dp, dr, dmn,V, dcount,dtot);
	    int ct;
	    cudaMemcpy(&ct,dcount,sizeof(int),cudaMemcpyDeviceToHost);
	    if (ct <= 1) break;
	}
	auto end = chrono::high_resolution_clock::now();
	chrono::duration<double> elapsed = end - start;
	int tot;
	cudaMemcpy(&tot,dtot,sizeof(int),cudaMemcpyDeviceToHost);
    cout << tot % 1000000007 << "\n";
    // cout << elapsed.count() << "\n";
	ofstream file("cuda.out");
	if (file.is_open()) 
      {
	    file << tot % 1000000007 << "\n";
	    file.close();
	}
	ofstream file2("cuda_timing.out");
	if (file2.is_open()) {
	    file2 << elapsed.count() << "\n";
	    file2.close();
	}
	cudaFree(d_edges);
	cudaFree(dp);
	cudaFree(dr);
	cudaFree(dmn);
	cudaFree(dcount);
	cudaFree(dtot);

	return 0;
}
