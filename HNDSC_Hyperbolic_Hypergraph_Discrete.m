% function [labels, S, obj_history, S_history] = HNDSC_Hyperbolic_Hypergraph_Discrete(X, c, lambda1, lambda2, options)
function [labels, S, obj_history] = HNDSC_Hyperbolic_Hypergraph_Discrete(X, c, lambda1, lambda2, options)
% HNDSC: Hyperbolic Hypergraph Normalized Doubly Stochastic Clustering (Robust Version)

    if nargin < 5; options = struct(); end
    if ~isfield(options, 'max_iter'); options.max_iter = 50; end
    if ~isfield(options, 'K'); options.K = 10; end
    
    max_iter = options.max_iter; 
    n = size(X, 1);
    
   %% 1. 计算双曲特征与超图拉普拉斯
    fprintf('计算庞加莱双曲距离...\n');
    D_hyp_clean = cal_poincare_dist(X); % 【保留真实的特征距离】
    
    D_hyp_poisoned = D_hyp_clean;       % 用于建图的污染距离
    % --- 拓扑结构扰动拦截钩子 (Topology Perturbation Hook) ---
    global TOPO_MASK_ADD TOPO_MASK_DEL;
    if ~isempty(TOPO_MASK_ADD), D_hyp_poisoned(TOPO_MASK_ADD) = 0; end
    if ~isempty(TOPO_MASK_DEL), D_hyp_poisoned(TOPO_MASK_DEL) = inf; end

    % 【核心修正】：目标函数中的距离惩罚 D_sq 必须使用真实的物理距离 D_hyp_clean！
    % 这样庞加莱映射的“跨簇距离膨胀”才能发挥防御作用。
    D_sq = D_hyp_clean.^2;

    % 只有建图（超图拉普拉斯 L_hyp）使用受污染的距离，模拟输入了错误的图结构
    L_hyp = construct_hyper_laplacian(X, D_hyp_poisoned, options.K);

%% 2. 谱引导的离散标签温和启动 (直接利用鲁棒超图)
    fprintf('  -> 执行基于超图拓扑的谱初始化...\n');
    
    % 2.1 强制保证超图拉普拉斯对称性 (防止 eigs 报错)
    L_sym = (L_hyp + L_hyp') / 2; 
    
%     % 2.2 求解超图拉普拉斯的前 c 个最小特征向量
%     % 这里直接求解我们精心构建的超图结构，它是全局最优的保证
%     opts.disp = 0; % 关闭输出
%     [F_init, ~] = eigs(L_sym, c, 'smallestreal', opts);
%     
%     % 2.3 特征向量行归一化 (投影到单位超球面上)
%     F_norm = sqrt(sum(F_init.^2, 2));
%     F_init = bsxfun(@rdivide, F_init, F_norm + 1e-12);
%     
%     % 2.4 获取极高质量的初始标签 Y^(0)
%     init_labels = kmeans(F_init, c, 'Replicates', 10, 'MaxIter', 100);

    % 2.2 求解超图拉普拉斯的前 c 个最小特征向量
    opts.v0 = ones(n,1); 
    [eig_vec, ~] = eigs(L_sym, c, 'smallestreal', opts);
    
    % =========================================================
    % 【核心提分点：NJW 行归一化 (超球面投影)】
    % 计算每一行的 L2 范数，加上 eps 防止除以 0
    row_norms = sqrt(sum(eig_vec.^2, 2)) + eps;
    % 将每一个元素除以其所在行的范数
    eig_vec_norm = bsxfun(@rdivide, eig_vec, row_norms);
    % =========================================================
    
    % 2.3 使用归一化后的特征在超球面上进行 K-Means 聚类
    % 增加 Replicates 次数，确保在球面上找到全局最优的初始锚点
    rng(42, 'twister');

    init_labels = kmeans(eig_vec_norm, c, 'Replicates', 20, 'MaxIter', 1000, 'EmptyAction', 'singleton');
    
    
%     % 2.5 转换为独热(One-hot)指示矩阵
%     Y_ind = zeros(n, c);
%     for i = 1:n
%         Y_ind(i, init_labels(i)) = 1;
%     end
% 
%     % 2.6 初始化自适应图 S (引入自适应均值，防止全部坍缩为 0)
%     % 这里不作为聚类依据，仅作为迭代的起点
%     if ~isfield(options, 'sigma'); options.sigma = 1; end
%     local_sigma = mean(sqrt(D_sq(:))) * options.sigma; % 根据数据自适应调整尺度
%     S = exp(-D_sq / (2 * local_sigma^2));
%     S = (S + S') / 2;
%     
%     obj_history = [];


% 2.5 转换为独热(One-hot)指示矩阵
    Y_ind = zeros(n, c);
    for i = 1:n
        Y_ind(i, init_labels(i)) = 1;
    end


%     % 2.6 初始化自适应图 S (引入 Zelnik-Manor 局部自适应核宽) ---全连接的稠密矩阵
%     % 取每个点到其第 K 个邻居的距离作为其专属局部尺度 sigma_i
%     % =========================================================
%     K_neighbor = min(options.K + 1, n); % 包含自身，因此找第 K+1 个最近点
%     [sorted_D, ~] = sort(D_hyp, 2, 'ascend');
%     sigma_vec = sorted_D(:, K_neighbor); 
%     
%     % 防御性编程：防止存在完全重叠的数据点导致局部 sigma 为 0
%     sigma_vec = max(sigma_vec, 1e-5); 
%     
%     % 可选：保留 options.sigma 作为一个微调乘子 (通常设为 1 即可)
%     if ~isfield(options, 'sigma'); options.sigma = 1; end
%     sigma_vec = sigma_vec * options.sigma;
%     
%     % 构建自适应分母矩阵: Sigma_mat(i,j) = sigma_i * sigma_j
%     Sigma_mat = sigma_vec * sigma_vec'; 
%     
%     % 计算自适应相似度矩阵 S
%     S = exp(-D_sq ./ Sigma_mat);
%     S = (S + S') / 2; % 保证严格对称

% =========================================================
    % 2.6 初始化图 S (严格复用全局统一的图构建函数)---稀疏的 K-NN 邻接矩阵
    % 保证消融实验中，V5 与 V1-V4 拥有完全相同的拓扑先验起点
    % =========================================================
    if ~isfield(options, 'sigma'); options.sigma = 1; end
    
    % 直接调用外部统一的自适应 KNN 图构建函数
    S = construct_eta(D_hyp_poisoned, options.K, options.sigma);
    
    obj_history = [];


    %% 3. 交替优化迭代
    fprintf('开始迭代优化 (Coordinate Descent)...\n');
%      S_history = cell(1, 10); % 预留空间
    for iter = 1:max_iter
        % Step 1: 投影梯度下降更新 S
        S = update_S_doubly_stochastic(S, D_sq, L_hyp, Y_ind, lambda1, lambda2);
%         if iter <= 10
%             S_history{iter} = S;
%         end
        
        % Step 2: 坐标下降更新 Y_ind
        [Y_ind, is_changed] = update_Y_coordinate_descent(S, Y_ind, c);
        
        % Step 3: 计算目标函数并记录
        curr_obj = calculate_obj(S, D_sq, L_hyp, Y_ind, lambda1, lambda2);
        obj_history = [obj_history; curr_obj];
        
        fprintf('  Iter %02d, Objective: %.4f\n', iter, curr_obj);
        if ~is_changed && iter > 5
            fprintf('坐标下降未产生标签变动，算法收敛。\n');
            break; 
        end
    end
    
    [~, labels] = max(Y_ind, [], 2);
end

%% ================= 子函数区域 =================

function [Y_ind, is_changed] = update_Y_coordinate_descent(S, Y_ind, c)
    n = size(S, 1);
    is_changed = false;
    d = sum(S, 2);
    vol = sum(Y_ind' * d, 2); % 预计算类簇体积

    for i = randperm(n)
        old_k = find(Y_ind(i, :), 1);
        if isempty(old_k), continue; end 
        
        best_k = old_k;
        max_score = -inf;
        
        for k = 1:c
            cut_ik = sum(S(i, Y_ind(:, k) > 0)); 
            % 核心防除零处理
            score = cut_ik / (vol(k) + 1e-12); 
            
            if score > max_score
                max_score = score;
                best_k = k;
            end
        end
        
        if best_k ~= old_k
            vol(old_k) = vol(old_k) - d(i);
            vol(best_k) = vol(best_k) + d(i);
            Y_ind(i, old_k) = 0;
            Y_ind(i, best_k) = 1;
            is_changed = true;
        end
    end
end

function S = update_S_doubly_stochastic(S_old, D_sq, L_hyp, Y_ind, lambda1, lambda2)
    n = size(S_old, 1);
    [~, l] = max(Y_ind, [], 2);
    Dist_Y = (l ~= l');
    
    Grad = S_old .* D_sq + lambda1 * (L_hyp * S_old) + lambda2 * Dist_Y;
    S = S_old - 0.01 * Grad; 
    S = max(S, 0);
    
    for i = 1:n
        % 调用修复后的投影函数
        S(i, :) = project_to_simplex(S(i, :));
    end
    S = (S + S') / 2; 
end

%% [关键修复 1] 单纯形投影 (防止隐式矩阵扩展)
function v = project_to_simplex(v)
    v_is_row = isrow(v);
    v_col = v(:); % 强制转为列向量 n x 1
    u = sort(v_col, 'descend');
    n = length(u);
    
    % 现在 u 和 cumsum(u) 都是 n x 1, (1:n)' 也是 n x 1，除法绝对安全
    rho = find(u + (1 - cumsum(u)) ./ (1:n)' > 0, 1, 'last');
    theta = (1 - sum(u(1:rho))) / rho;
    v_proj = max(v_col + theta, 0);
    
    % 还原为原始形状
    if v_is_row
        v = v_proj';
    else
        v = v_proj;
    end
end


%% [关键修复 3] 目标函数计算 (防逆矩阵奇异)
function obj = calculate_obj(S, D_sq, L_hyp, Y_ind, l1, l2)
    term1 = sum(sum((S.^2) .* D_sq));
    term2 = l1 * trace(S' * L_hyp * S);
    
    d = sum(S, 2);
    D_s = diag(d);
    L_s = D_s - S;
    
    vol_matrix = Y_ind' * D_s * Y_ind;
    cut_matrix = Y_ind' * L_s * Y_ind;
    
    % 使用伪逆 pinv 或加上单位阵微扰，防止某类为空导致矩阵不可逆
    inv_vol = pinv(vol_matrix + 1e-12 * eye(size(vol_matrix)));
    term3 = l2 * trace(inv_vol * cut_matrix);
    
    obj = term1 + term2 + term3;
end