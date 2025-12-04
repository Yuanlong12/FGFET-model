import numpy as np
from scipy.integrate import solve_ivp
from matplotlib import pyplot as plt
#constants
e=1.6e-19                  # C (elementary charge)
kb=1.38e-23                 # J/K (Boltzmann constant)
T=300                       # K (temperature)
kbT=0.026                   # V (thermal voltage)
m0 = 9.11e-31      # 电子静止质量 (kg)


#介电常数等参数
eps_ox = 3.4     # tunnel layer, dielectric constant for hBN
eps0 = 8.85e-14  # 真空介电常数 (F/cm)
e = 1.6e-19      # 电子电荷 (C)
h_planck = 6.626e-34 # Planck常数 (J s)

def coeff(m, phi):
    A = e**3/(8*np.pi*h_planck*phi*e)
    B = -8/3*np.pi*np.sqrt(2*m*m0)*(phi*e)**(3/2)/(h_planck*e)
    return A, B

#生成分段的脉冲波形，方便solve_ivp函数求解, t_uplim为总时间，t_pulse为脉冲宽度，脉冲宽度范围内为V_pulse，脉冲范围外为0
def segments_to_pulse(t_pulse, V_pulse, t_llim=1e-9, t_uplim=100):
    t_spans = []
    Max_steps = []
    V_cg = []

    # Step 1: 分段生成从 t_llim 到 t_pulse 的时间区间
    low = t_llim
    while low < t_pulse:
        up = min(low * 10, t_pulse)  # 确保不超过 t_pulse
        t_spans.append((low, up))
        Max_steps.append(low / 100)
        V_cg.append(V_pulse)
        low = up

    # Step 2: 分段生成从 t_pulse 到 t_uplim 的时间区间
    while low < t_uplim:
        up = min(low * 10, t_uplim)
        t_spans.append((low, up))
        Max_steps.append(low / 100)
        V_cg.append(0)
        low = up

    return t_spans, Max_steps, V_cg

# segments_to_pulse与segments_to_step的区别在于，segments_to_pulse的V_cg是会改变的，而segments_to_step的V_cg是固定的。

# 针对电压扫描，生成每个电压步长对应的时间段，例如电压时间间隔为10 ms，则t_uplim为10 ms
def segments_to_step(t_uplim, t_llim=1e-9):
    t_spans = []
    Max_steps =[]
    low = t_llim
    for i in range (int(np.log10(t_uplim/t_llim))):
        up = low*10
        t_spans.append((low, up))
        Max_steps.append(low/100)
        low = up
    return t_spans, Max_steps
    #   相当于是生成一个时间段，然后每个时间段一百个点，这段函数输出了的t_spans, Max_steps就是时间段和该时间段里面的时间点

# 若 t_uplim=1e-3s（1 毫秒），t_llim=1e-9s：
# 计算循环次数：log10(1e-3 / 1e-9) = log10(1e6) = 6 → 循环 6 次。
# t_spans 结果为：
# [(1e-9, 1e-8), (1e-8, 1e-7), (1e-7, 1e-6), (1e-6, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3)]
# Max_steps 结果为：
# [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
# 可见，时间区间按 10 倍指数增长，步长也按比例增大，既保证了早期快速变化的模拟精度，又提高了后期的计算效率。
# 这句话的本质是：计算 “从起始时间 t_llim 开始，每次把时间扩大 10 倍，需要扩大几次才能接近 t_uplim”，然后让循环执行这么多次。
# 例如：
# 若 t_llim=1e-9，t_uplim=1e-6（1 微秒）：
# t_uplim/t_llim = 1e3 → log10(1e3)=3 → 循环 3 次，生成 3 个区间：
# (1e-9,1e-8) → (1e-8,1e-7) → (1e-7,1e-6)

# 生成双向扫描模式下的电压列表，每个电压施加时间为上述t_step=t_uplim
def dual_sweep(init, low, high, stepsize):
    V = []
    V.extend(np.linspace(init, high, int((high-init)/stepsize), endpoint=False))
    V.extend(np.linspace(high, low, int((high-low)/stepsize), endpoint=False))
    V.extend(np.linspace(low, high, int((high-low)/stepsize), endpoint=False))
    return np.array(V)
# np.linspace(a, b, n)：生成从 a 到 b 的 n 个等间隔电压点（包含 a，不包含 b，因为 endpoint=False）。
# 点数计算：int((high-init)/stepsize) 确保电压从 init 到 high 按 stepsize 递增（如从 2V 到 5V，步长 1V，会生成 2V、3V、4V）。



#定义浮栅晶体管器件对象

class FloatingGateTransistor:
    def __init__(self, t_ox=10e-9, cell_area=1e-10, GCR=0.8, m_p=1.33, phi_p=1.8, m_n=1.33, phi_n=1.2, Vth0=0, Vth_fg=0):
        # Vth_fg # Fg threshold calibration relative to zero FG bias, according to float gate transfer curve
        # Vth0, initial threshold voltage (V)
        # 如果以浮栅电荷为0的电流提取阈值，则无需校准，即Vth0=0 
        # 如果以某一特定Ids（例如10nA）条件提取浮栅晶体管阈值参数，则需计算相对浮栅电荷0值（例如Ids=500nA）的阈值电压差，用来校准获得当前阈值条件的浮栅电荷量
        self.t_ox = t_ox
        self.cell_area = cell_area
        self.GCR = GCR
        self.C_fg = eps_ox * eps0 * self.cell_area / self.t_ox  # 浮栅电容 (F)
        self.C_cg = self.C_fg / (1 - GCR)  # 控制栅电容 (F)
        
        self.m_p = m_p
        self.phi_p = phi_p
        self.m_n = m_n
        self.phi_n = phi_n
        self.A_p, self.B_p = coeff(self.m_p, self.phi_p) #计算正向偏压之下FN隧穿电流相关的参数
        self.A_n, self.B_n = coeff(self.m_n, self.phi_n) #计算负向偏压之下FN隧穿电流相关的参数
        self.ratio =1 # 用于以后变化，目前没有用
        self.read_time = 100
        self.min_step_size = 1e-9 #时序求解的默认最小步长
        
        #初始化浮栅电荷和阈值电压
        self.Vth_fg = Vth_fg #threshold (at Ids = ?? nA) relative to zero float gate potential
        self.Vth0 = Vth0 
        self.Vth = self.Vth0 #update threhsold voltage with float gate charge, equals to Vth0 at the intial stage with zero float gate charge
        self.Q0 = 0  # 初始0浮栅电荷
        self.Q = -(self.Vth*self.GCR-self.Vth_fg)*(self.C_fg+self.C_cg) # update float gate charge
        self.E_ox = self.Q/(self.C_fg+self.C_cg)/self.t_ox  # 初始氧化层电场
        
        self.status = (self.Vth, self.Q, self.E_ox)  # 用于存储当前状态 (Vth, Q, E_ox)
        
    def reset(self): #避免某个方法修改后，初始参数发生改变，调用其他方法前，对初始参数进行重置
        self.Vth = self.Vth0
        self.Q = -(self.Vth*self.GCR-self.Vth_fg)*(self.C_fg+self.C_cg)
        self.Q0 = 0  # 初始0浮栅电荷
        self.E_ox = self.Q/(self.C_fg+self.C_cg)/self.t_ox
        self.status = (self.Vth, self.Q, self.E_ox)  # 重置状态 (Vth, Q, E_ox)
        
    def dQdt(self, t, Q, Vcg):
        E_ox = (Vcg * self.GCR + Q / (self.C_cg + self.C_fg)) / self.t_ox
        if abs(E_ox) <= 1e2:
            return 0
        
        #正压下，认为是空穴从沟道隧穿至浮栅，可以调整，重要的是电子、空穴有效质量、势垒等信息， 用p，n正负表达更好？
        if E_ox < 0:
            A = self.A_n
            B = self.B_n
            J = A * E_ox**2 * np.exp(B / abs(E_ox))
        else:
            A = self.A_p
            B = self.B_p
            J = A * E_ox**2 * np.exp(B / abs(E_ox))
        dQ = -np.sign(E_ox)*J * self.cell_area*self.ratio #根据电场方向确定浮栅电荷变化
        
        return dQ

    
    def ProgErase_pulse(self, t_pulse, V_pulse, Vth_0=1.0, Vth_fg=0, plot = False): 
        #Vth0 is the initial threshold voltage (at Ids = ?? nA) before program or erase pulse
        #V_fg is the threshold voltage under float gate modulation (at Ids = ?? nA)
        #delta_Vth0 = -delta_Q/((self.C_cg + self.C_fg) * self.GCR)
        
        self.reset()  # 重置状态
        # 存储结果
        t_all = []
        Q_all = []
        E_all = []
        
        self.Vth = Vth_0  # 更新初始阈值电压
        self.Vth_fg = Vth_fg  # 更新浮栅阈值电压
        self.Q = -(self.Vth*self.GCR-self.Vth_fg)*(self.C_fg+self.C_cg) # update float gate charge
        t_span, max_step, V_cg  = segments_to_pulse(t_pulse, V_pulse, self.min_step_size, self.read_time)
        # 分段求解
        #injection 
        for t_span, max_step, V_cg in zip(t_span, max_step, V_cg):
            sol = solve_ivp(self.dQdt, t_span, [self.Q], args=(V_cg,), method='RK45', max_step=max_step) # use self.Q as initial value, thereby automatically considers the initial cahrge state
            t_all.extend(sol.t)
            Q_all.extend(sol.y[0])
            E_all.extend((V_cg*self.GCR+sol.y[0]/(self.C_cg+self.C_fg))/self.t_ox)
            self.Q = sol.y[0][-1]  # 读取最终电荷 @ self.readtime
        self.E_ox = E_all[-1]
        self.Vth = -self.Q/((self.C_cg+self.C_fg))/self.GCR+Vth_fg/self.GCR #根据电荷反过来更新器件的阈值电压
        DELTA_Vth = self.Vth - Vth_0  # 计算浮栅电压变化  !!! 符号存在问题？
        
        # 绘图部分，给出脉冲作用下电荷注入和电场变化情况
        if plot:
            fig, ax1 = plt.subplots(figsize=(10, 6))

            # 绘制动态模型
            ax1.plot(t_all, Q_all, 'r-', label='injected charge')
            ax1.set_xscale('log')
            ax1.set_yscale('linear')
            ax1.set_xlabel('time (s)', fontsize=12)
            ax1.set_ylabel('Q (C)', color='r', fontsize=12)
            ax1.tick_params(axis='y', labelcolor='r')
            ax1.grid(True, which='both', linestyle='--')

            # 创建第二个坐标轴，共享 x 轴
            ax2 = ax1.twinx()
            # 绘制静态模型
            ax2.plot(t_all, E_all, 'b--', label='electric field')
            ax2.set_ylabel('Electric field (V/m)', color='b', fontsize=12)

            #ax2.set_yscale('log')
            ax2.tick_params(axis='y', labelcolor='b')

            # 设置标题
            ax1.set_title('Charge vs. Pulse Width (With Floating Gate Feedback)', fontsize=14)

            # 显示图例
            fig.legend(loc='upper right', bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)

            plt.show()
        
        self.status = (self.Vth, self.Q, self.E_ox)  # 更新状态
        return DELTA_Vth, t_all, Q_all, E_all  # 返回阈值电压变化、时间、电荷和电场列表
    
#     模拟过程：
# 初始化：
# 初始阈值电压 Vth_0 = 1.0V，调用 reset() 确保器件处于初始状态。
# segments_to_pulse 生成 3 个时间区间：[(0, 10ns), (10ns, 500ns), (500ns, 1μs)]，对应步长 [1ns, 10ns, 50ns]，电压均为 5V。
# 第一区间（0~10ns）：
# 调用 solve_ivp 计算此区间的 dQ/dt，得到电荷随时间快速上升的曲线（如从 0 增加到 2e-18 C）。
# t_all 记录 [0, 1ns, ..., 10ns]，Q_all 记录对应电荷值，E_all 记录电场变化。
# 更新 self.Q = 2e-18 C（此区间最终电荷）。
# 第二区间（10ns~500ns）：
# 以上一区间的 2e-18 C 为初始电荷，继续计算，电荷增速放缓（如增加到 5e-18 C）。
# 数据追加到总列表，self.Q 更新为 5e-18 C。
# 第三区间（500ns~1μs）：
# 电荷逐渐饱和（如增加到 6e-18 C），数据继续追加。
# 最终计算：
# 脉冲结束后，根据最终电荷 6e-18 C 计算阈值电压 self.Vth = 1.8V。
# 阈值变化量 DELTA_Vth = 1.8V - 1.0V = 0.8V（正值表示编程后阈值升高）。
# 输出结果：
# 返回 DELTA_Vth=0.8V，以及全程的时间、电荷、电场数据。若 plot=True，会生成图表展示电荷如何随时间积累、电场如何变化。
    
    def charge_stepwise(self, V_cg, t_step): # no relaxation is considered, making it suitable for hysteresis sweep
        # 存储结果
        t_all = []
        Q_all = []
        E_all = []
            
        # 分段求解
        t_spans, max_stepsizes = segments_to_step(t_step, t_llim=1e-9)

        #injection 
        for t_span, max_step in zip(t_spans, max_stepsizes):
            sol = solve_ivp(self.dQdt, t_span, [self.Q], args=(V_cg,), method='RK45', max_step=max_step)
            t_all.extend(sol.t)
            Q_all.extend(sol.y[0])
            E_all.extend((V_cg*self.GCR+sol.y[0]/(self.C_cg+self.C_fg))/self.t_ox)
            self.Q = sol.y[0][-1]  # 更新初始条件
        self.E = E_all[-1]
        #DELTA_Vth = self.Q/((self.C_cg+self.C_fg)*self.GCR) - Vth0  # 计算浮栅电压变化
        self.status = (self.status[0], self.Q, self.E)  # 更新状态，不更新vth项
        return self.E*self.t_ox  # 返回电场值，单位为V/m
    # 调用 self.charge_stepwise(14, 0.1) 计算在 14V 电压下停留 0.1 秒后的浮栅电压  是个很好的例子
    
    def hysteresis_sweep(self, V_low, V_high, step_size, t_step, plot=None):
        # 生成双向扫描模式下的电压列表
        V_list = dual_sweep(0, V_low, V_high, step_size)
        
        # 存储结果
        Q_all = []
        E_all = []
        for V in V_list:
            self.charge_stepwise(V, t_step)
            #用当前Q来更新初始条件
            Q_all.append(self.status[1])  # 存储电荷
            E_all.append(self.status[2])  # 存储电场
        
        if plot:
            fig, ax1 = plt.subplots(figsize=(10, 6))

            # 绘制动态模型
            ax1.plot(V_list, Q_all, 'r-', label='injected charge')
            ax1.set_yscale('linear')
            ax1.set_xlabel('V_cg (V)', fontsize=12)
            ax1.set_ylabel('Q (C)', color='r', fontsize=12)
            ax1.tick_params(axis='y', labelcolor='r')
            ax1.grid(True, which='both', linestyle='--')

            # 创建第二个坐标轴，共享 x 轴
            ax2 = ax1.twinx()
            # 绘制静态模型
            ax2.plot(V_list, E_all, 'b--', label='electric field')
            ax2.set_ylabel('Electric field (V/m)', color='b', fontsize=12)

            #ax2.set_yscale('log')
            ax2.tick_params(axis='y', labelcolor='b')

            # 设置标题
            ax1.set_title('Charge vs. Pulse Width (With Floating Gate Feedback)', fontsize=14)

            # 显示图例
            fig.legend(loc='upper right', bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)

            plt.show()
        max_E = np.max(E_all)
        min_E = np.min(E_all)
        print(f"Max electric field: {max_E} V/m")
        print(f"Min electric field: {min_E} V/m")
        return max_E, min_E
            
    def Prog_Erase_map(self, V_progs, t_pulses, Vth_0=0, Vth_fg=0):
        # 存储结果
        Vth = []
        for V_prog in V_progs:
            
            for t_pulse in t_pulses:
                vth = self.ProgErase_pulse(t_pulse, V_prog, Vth_0=Vth_0, Vth_fg=Vth_fg, plot=False)
                Vth.append(vth)
        
        return np.array(Vth)
    
    def float_gate_potential(self, V_cg = 10, V_step = 2, t_step = 1e-1, tol = 0.05, iter = 5):
          
        # positive direction, Vfg_pos
        self.reset()
        for i in range(iter):
            Vfg_0=self.charge_stepwise(V_cg+i*V_step, t_step=t_step)  #1s to reach equalibrium
            Vfg_pos=self.charge_stepwise(V_cg+(i+1)*V_step, t_step=t_step)
            if abs((Vfg_pos-Vfg_0)/Vfg_pos) <= tol:  # positive direction
                break
        # negative direction, Vfg_neg    
        self.reset()
        for i in range(iter):
            Vfg_0=self.charge_stepwise(-(V_cg+i*V_step), t_step=t_step)  #1s to reach equalibrium
            Vfg_neg=self.charge_stepwise(-(V_cg+(i+1)*V_step), t_step=t_step)
            if abs((Vfg_neg-Vfg_0)/Vfg_neg) <= tol:  # positive direction
                break        
        
        return Vfg_pos, Vfg_neg    
    


def iter_callback(params, iter, resid, *args, **kwargs):
    
    global best_params, best_residual

    current_residual = np.sum(resid**2)

    if current_residual < best_residual:
        best_residual = current_residual
        best_params = params.copy()  # 保存当前最优参数

    if iter > 0 and iter % 1 == 0:
        print(f"Iteration {iter}, Residual: {current_residual:.6f}")



def _process_single_point(args): #用于多核并行计算的函数， 通过arg传入所有参数
    V_prog_i, t_prog_i, Vth_ref_i, phi_p, m_p, phi_n, m_n, Vth_fg, t_ox, GCR = args
    x = FloatingGateTransistor(m_p=m_p, phi_p=phi_p, m_n=m_n, phi_n=phi_n, 
                               Vth_fg=Vth_fg,
                               t_ox=t_ox,
                               GCR=GCR)
                               
    x.read_time = 5
    Delta_Vth_i, _, _, _ = x.ProgErase_pulse(t_prog_i, V_prog_i, Vth_0=Vth_ref_i, plot=False)
    return Delta_Vth_i

        
if __name__ == "__main__":
    # 测试代码
    fgt = FloatingGateTransistor(GCR = 0.625)
    Vth = fgt.ProgErase_pulse(1e-6, -20, Vth_0=0, Vth_fg0=0, plot=False)
    print(f"Threshold voltage after programming: {Vth} V")
    
    # 测试浮栅电位
    Vfg_pos, Vfg_neg = fgt.float_gate_potential(V_cg=10, V_step=2, t_step=1e-1)
    print(f"Positive float gate potential: {Vfg_pos} V")
    print(f"Negative float gate potential: {Vfg_neg} V")
