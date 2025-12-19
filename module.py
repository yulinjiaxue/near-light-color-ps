import torch
from torch import nn
from torchmeta.modules import (MetaModule, MetaSequential)
from torchmeta.modules.utils import get_subdict
import numpy as np
from collections import OrderedDict
import math
import torch.nn.functional as F
device = torch.device("cuda:0")
from sutils import diff_operators
from rusinkiewicz import to_rusinkiewicz_coords

from handle_d import handle
from handle_d import handle2
from handle_d import handle3
import copy
class BatchSinResLinear(nn.Linear, MetaModule):
    '''A linear meta-layer that can deal with batched weight matrices and biases, as for instance output by a
    hypernetwork.'''
    __doc__ = nn.Linear.__doc__
 
    def forward(self, input, params=None):
        if params is None:
            params = OrderedDict(self.named_parameters())
            
        bias = params.get('bias', None)
        weight = params['weight']
 
        output_l = input.matmul(weight.permute(*[i for i in range(len(weight.shape) - 2)], -1, -2))
        output_l += bias.unsqueeze(-2)
 
        output_s = torch.sin(30 * output_l)
        output = output_s + input
 
        return output

 
class BatchLinear(nn.Linear, MetaModule):
    '''A linear meta-layer that can deal with batched weight matrices and biases, as for instance output by a
    hypernetwork.'''
    __doc__ = nn.Linear.__doc__
 
    def forward(self, input, params=None):
        if params is None:
            params = OrderedDict(self.named_parameters())
 
        bias = params.get('bias', None)
        weight = params['weight']
        output = input.matmul(weight.permute(*[i for i in range(len(weight.shape) - 2)], -1, -2))
        output += bias.unsqueeze(-2)
        return output
 
 
 

class Sine(nn.Module):
    def __init(self):
        super().__init__()
 
    def forward(self, input):
        # See paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for discussion of factor 30
        return torch.sin(30 * input)
 
 
 
class SaturateActivation(nn.Module):
    def __init__(self, low, high):
        super(SaturateActivation, self).__init__()
        self.low = low
        self.high = high

    def forward(self, x):
        # 将输入缩放到 [0, 1]
        x_scaled = (x - x.min()) / (x.max() - x.min())
        # 将缩放后的输入映射到 [low, high]
        return self.low + (self.high - self.low) * x_scaled
    
class FCResBlock(MetaModule):
    '''A fully connected neural network that also allows swapping out the weights when used with a hypernetwork.
    Can be used just as a normal neural network though, as well.
    '''
 
    def __init__(self, in_features, out_features, num_hidden_layers, hidden_features,
                 outermost_linear=False, nonlinearity='relu', weight_init=None, last_layer_offset=None):
        super().__init__()
 
        self.first_layer_init = None
 
        # Dictionary that maps nonlinearity name to the respective function, initialization, and, if applicable,
        # special first-layer initialization scheme
        # 'sine':(Sine(), sine_init, first_layer_sine_init),
        # 'sine':(Sine(), init_weights_xavier, None),
        nls_and_inits = {'sine1':(Sine(), sine_init, first_layer_sine_init),
                         'relu':(nn.ReLU(inplace=True), init_weights_normal, None),
                         'sigmoid':(nn.Sigmoid(), init_weights_xavier, None),
                         'tanh':(nn.Tanh(), init_weights_xavier, None),
                         'selu':(nn.SELU(inplace=True), init_weights_selu, None),
                         'softplus':(nn.Softplus(), init_weights_normal, None),
                         'elu':(nn.ELU(inplace=True), init_weights_elu, None)}
 
        nl, nl_weight_init, first_layer_init = nls_and_inits[nonlinearity]
        if weight_init is not None:  # Overwrite weight init if passed
            self.weight_init = weight_init
        else:
            self.weight_init = nl_weight_init
        self.net = []
        self.net.append(MetaSequential(
            BatchLinear(in_features, hidden_features), nl
        ))
 
        for i in range(num_hidden_layers):
            self.net.append(MetaSequential(
                BatchSinResLinear(hidden_features, hidden_features)
            ))
        if outermost_linear:
            self.net.append(MetaSequential(BatchLinear(hidden_features, out_features)
            ))
        else:
            self.net.append(MetaSequential(
                BatchLinear(hidden_features, out_features),nl
            ))
 
        self.net = MetaSequential(*self.net)
 
        if self.weight_init is not None:
            self.net.apply(self.weight_init)
 
        if first_layer_init is not None: # Apply special initialization to first layer, if applicable.
            self.net[0].apply(first_layer_init)
 
 
        if last_layer_offset is not None: # Apply special initialization to last layer, if applicable.
            self.net[-1][0].bias.data.fill_(last_layer_offset)
            # uniform_bias = torch.rand(self.net[-1][0].out_features) * (35 - 32.5) + 32.5
            # self.net[-1][0].bias.data = uniform_bias

    def forward(self, coords, params=None, **kwargs):
        if params is None:
            params = OrderedDict(self.named_parameters())
        
        output = self.net(coords, params=get_subdict(params, 'net'))
        # output = torch.clamp(output,min,max)
        # output = self.net(coords)
        return output

class MultiResolutionHashEncoding(nn.Module):
    def __init__(self, in_features, hash_size, num_resolutions):
        super().__init__()
        self.in_features = in_features
        self.hash_size = hash_size
        self.num_resolutions = num_resolutions

        # 随机生成哈希函数参数
        self.hash_params = nn.ParameterList([
            nn.Parameter(torch.randn(in_features, hash_size)) for _ in range(num_resolutions)
        ])

    def forward(self, coords):
        # coords: (batch_size, num_points, in_features)
        batch_size, num_points, in_features = coords.shape
        coords = coords.view(-1, in_features)  # 展平为 (batch_size * num_points, in_features)

        # 计算多分辨率哈希编码
        hash_values = []
        for i in range(self.num_resolutions):
            hash_value = torch.matmul(coords, self.hash_params[i])  # 计算哈希值
            hash_value = torch.tanh(hash_value)  # 使用 tanh 将结果限制在 [-1, 1] 范围内
            hash_values.append(hash_value)

        # 将所有分辨率的哈希编码拼接在一起
        hash_values = torch.cat(hash_values, dim=-1)  # (batch_size * num_points, hash_size * num_resolutions)

        # 将结果的形状恢复为 (batch_size, num_points, hash_size * num_resolutions)
        hash_values = hash_values.view(batch_size, num_points, -1)

        return hash_values

class SingleBVPNet(MetaModule):
    '''A canonical representation network for a BVP.'''
 
    def __init__(self, out_features=1, type='sine1', in_features=2,
                 mode='mlp', hidden_features=256, num_hidden_layers=3, **kwargs):
        super().__init__()
        self.mode = mode
 
        self.image_downsampling = ImageDownsampling(sidelength=kwargs.get('sidelength', None),
                                                    downsample=kwargs.get('downsample', False))
 
        offset = kwargs.get('last_layer_offset',  0.0)
        network_type = kwargs.get('net_type',  'FC')
        hash_size=64
        num_resolutions=4
        self.MultiResolutionHashEncoding = MultiResolutionHashEncoding(in_features=in_features,
                                                                        num_resolutions=num_resolutions,
                                                                        hash_size=hash_size)
        self.net = FCResBlock(in_features=hash_size*num_resolutions, out_features=out_features,
                                  num_hidden_layers=num_hidden_layers,
                                  hidden_features=hidden_features, outermost_linear=True, nonlinearity=type,
                                  last_layer_offset=offset)
 
        for _, param in self.named_parameters():
            param.requires_grad_(True)
    def forward(self, model_input,params=None):
        if params is None:
            params = OrderedDict(self.named_parameters())
 
        # Enables us to compute gradients w.r.t. coordinates
        coords_org = model_input['coords'].clone().detach().requires_grad_(True)
        print("model_input",coords_org.shape)
    
        coords = coords_org
        MultiResolutionHashEncoding = self.MultiResolutionHashEncoding(coords)
        output = self.net(MultiResolutionHashEncoding, params=get_subdict(params, 'net'))

        output = torch.abs(output) + 1e-3 # make sure the depth is in the front of the camera
        return {'model_in': coords, 'model_out': output}
 
class FCBlock(MetaModule):
    '''A fully connected neural network that also allows swapping out the weights when used with a hypernetwork.
    Can be used just as a normal neural network though, as well.
    '''

    def __init__(self, in_features, out_features, num_hidden_layers, hidden_features,
                 outermost_linear=False, nonlinearity='relu', weight_init=None, last_layer_offset=None):
        super().__init__()

        self.first_layer_init = None

        # Dictionary that maps nonlinearity name to the respective function, initialization, and, if applicable,
        # special first-layer initialization scheme
        nls_and_inits = {'sine':(Sine(), sine_init, first_layer_sine_init),
                         'relu':(nn.ReLU(inplace=True), init_weights_normal, None),
                         'sigmoid':(nn.Sigmoid(), init_weights_xavier, None),
                         'tanh':(nn.Tanh(), init_weights_xavier, None),
                         'selu':(nn.SELU(inplace=True), init_weights_selu, None),
                         'softplus':(nn.Softplus(), init_weights_normal, None),
                         'elu':(nn.ELU(inplace=True), init_weights_elu, None)}

        nl, nl_weight_init, first_layer_init = nls_and_inits[nonlinearity]

        if weight_init is not None:  # Overwrite weight init if passed
            self.weight_init = weight_init
        else:
            self.weight_init = nl_weight_init

        self.net = []
        self.net.append(MetaSequential(
            BatchLinear(in_features, hidden_features), nl
        ))

        for i in range(num_hidden_layers):
            self.net.append(MetaSequential(
                BatchLinear(hidden_features, hidden_features), nl
            ))

        if outermost_linear:
            self.net.append(MetaSequential(BatchLinear(hidden_features, hidden_features)))
        else:
            self.net.append(MetaSequential(
                BatchLinear(hidden_features, hidden_features), nl
            ))
        # self.net.append(MetaSequential(
        #         BatchLinear(hidden_features, out_features), nl
        #     ))

        self.net = MetaSequential(*self.net)

        if self.weight_init is not None:
            self.net.apply(self.weight_init)

        if first_layer_init is not None: # Apply special initialization to first layer, if applicable.
            self.net[0].apply(first_layer_init)


        if last_layer_offset is not None: # Apply special initialization to last layer, if applicable.
            self.net[-1][0].bias.data.fill_(last_layer_offset)
        
        self.R=MetaSequential(
                BatchLinear(hidden_features, out_features),nl
            )
        self.G=MetaSequential(
            BatchLinear(hidden_features, out_features), nl
        )
        self.B=MetaSequential(
            BatchLinear(hidden_features, out_features), nl
        )

        
    def forward(self, coords, params=None, **kwargs):
        if params is None:
            params = OrderedDict(self.named_parameters())

        output_tmp = self.net(coords, params=get_subdict(params, 'net'))
        R=self.R(output_tmp[0])
        print("R",R.shape)
        G=self.G(output_tmp[1])
        B=self.B(output_tmp[2])
        output=torch.cat([R,G,B],dim=1)
        return output
class PosEncodingNeRF(nn.Module):
    '''Module to add positional encoding as in NeRF [Mildenhall et al. 2020].'''
    def __init__(self, in_features, sidelength=None, fn_samples=None, use_nyquist=True):
        super().__init__()

        self.in_features = in_features

        if self.in_features == 3:
            self.num_frequencies = 10
        elif self.in_features == 2:
            assert sidelength is not None
            if isinstance(sidelength, int):
                sidelength = (sidelength, sidelength)
            self.num_frequencies = 4
            if use_nyquist:
                self.num_frequencies = self.get_num_frequencies_nyquist(min(sidelength[0], sidelength[1]))
        elif self.in_features == 1:
            assert fn_samples is not None
            self.num_frequencies = 4
            if use_nyquist:
                self.num_frequencies = self.get_num_frequencies_nyquist(fn_samples)

        self.out_dim = in_features + 2 * in_features * self.num_frequencies

    def get_num_frequencies_nyquist(self, samples):
        nyquist_rate = 1 / (2 * (2 * 1 / samples))
        return int(math.floor(math.log(nyquist_rate, 2)))

    def forward(self, coords):
        coords = coords.view(coords.shape[0], -1, self.in_features)

        coords_pos_enc = coords
        for i in range(self.num_frequencies):
            for j in range(self.in_features):
                c = coords[..., j]

                sin = torch.unsqueeze(torch.sin((2 ** i) * np.pi * c), -1)
                cos = torch.unsqueeze(torch.cos((2 ** i) * np.pi * c), -1)

                coords_pos_enc = torch.cat((coords_pos_enc, sin, cos), axis=-1)

        return coords_pos_enc.reshape(coords.shape[0], -1, self.out_dim)
class brdfNet(MetaModule):   
    def __init__(self, out_features=3, type='sine1', in_features=3,
                 mode='mlp', hidden_features=256, num_hidden_layers=3, **kwargs):
        super().__init__()
        self.mode = mode
        self.positional_encoding = PosEncodingNeRF(in_features=in_features,
                                                       sidelength=kwargs.get('sidelength', None),
                                                       fn_samples=kwargs.get('fn_samples', None),
                                                       use_nyquist=kwargs.get('use_nyquist', True))
        in_features = self.positional_encoding.out_dim
        self.image_downsampling = ImageDownsampling(sidelength=kwargs.get('sidelength', None),
                                                    downsample=kwargs.get('downsample', False))
 
        offset = kwargs.get('last_layer_offset',  0.0)
        network_type = kwargs.get('net_type',  'FC')
        self.net = FCBlock(in_features=in_features, out_features=out_features,
                                  num_hidden_layers=num_hidden_layers,
                                  hidden_features=hidden_features, outermost_linear=False, nonlinearity=type,
                                  last_layer_offset=offset)
                        
        for _, param in self.named_parameters():
            param.requires_grad_(True)
        
    def forward(self, model_input, params=None):
        if params is None:
            params = OrderedDict(self.named_parameters())
        coords = model_input.clone().detach().requires_grad_(True)
        coords = self.image_downsampling(coords)
        coords = self.positional_encoding(coords)
        output = self.net(coords, params=get_subdict(params, 'net'))

        return output
 
 
class module(MetaModule):
    def __init__(self, imgsidelength,gt,**kwargs):
        super().__init__()
        self.model1=SingleBVPNet(type='sine1', mode='mlp', out_features=1,
                                 sidelength=imgsidelength, num_hidden_layers = 5, hidden_features = 256,
                                 net_type = "FCRes",
                                 last_layer_offset = 3.5)
        self.model2=brdfNet(type='relu', mode='mlp', out_features=1,
                                 sidelength=imgsidelength, num_hidden_layers = 3,hidden_features = 128,
                                 net_type = "FCRes",
                                 last_layer_offset = 0) 

        self.params=OrderedDict(self.named_parameters())
        self.gt=gt
    
    def forward(self,model_input):
            output_zz=self.model1(model_input)
            p,point_set_np,led_q,normal_dir_np,L=handle(output_zz,self.gt)
            output_p = self.model2(p)
            return output_p,output_zz,point_set_np,led_q,normal_dir_np,L
    

 
class ImageDownsampling(nn.Module):
    '''Generate samples in u,v plane according to downsampling blur kernel'''
 
    def __init__(self, sidelength, downsample=False):
        super().__init__()
        if isinstance(sidelength, int):
            self.sidelength = (sidelength, sidelength)
        else:
            self.sidelength = sidelength
 
        if self.sidelength is not None:
            self.sidelength = torch.Tensor(self.sidelength).cuda().float()
        else:
            assert downsample is False
        self.downsample = downsample
 
    def forward(self, coords):
        if self.downsample:
            return coords + self.forward_bilinear(coords)
        else:
            return coords
 
    def forward_box(self, coords):
        return 2 * (torch.rand_like(coords) - 0.5) / self.sidelength
 
    def forward_bilinear(self, coords):
        Y = torch.sqrt(torch.rand_like(coords)) - 1
        Z = 1 - torch.sqrt(torch.rand_like(coords))
        b = torch.rand_like(coords) < 0.5
 
        Q = (b * Y + ~b * Z) / self.sidelength
        return Q
 

########################
# Encoder modules

 
 
########################
# Initialization methods
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # For PINNet, Raissi et al. 2019
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    # grab from upstream pytorch branch and paste here for now
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.
 
    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
 
        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)
 
        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()
 
        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
 
        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor
 
 
def init_weights_trunc_normal(m):
    # For PINNet, Raissi et al. 2019
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    if type(m) == BatchLinear or type(m) == nn.Linear:
        if hasattr(m, 'weight'):
            fan_in = m.weight.size(1)
            fan_out = m.weight.size(0)
            std = math.sqrt(2.0 / float(fan_in + fan_out))
            mean = 0.
            # initialize with the same behavior as tf.truncated_normal
            # "The generated values follow a normal distribution with specified mean and
            # standard deviation, except that values whose magnitude is more than 2
            # standard deviations from the mean are dropped and re-picked."
            _no_grad_trunc_normal_(m.weight, mean, std, -2 * std, 2 * std)
 
 
def init_weights_normal(m):
    if type(m) == BatchLinear or type(m) == nn.Linear:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')
 
 
def init_weights_selu(m):
    if type(m) == BatchLinear or type(m) == nn.Linear:
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            nn.init.normal_(m.weight, std=1 / math.sqrt(num_input))
 
 
def init_weights_elu(m):
    if type(m) == BatchLinear or type(m) == nn.Linear:
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            nn.init.normal_(m.weight, std=math.sqrt(1.5505188080679277) / math.sqrt(num_input))
 
 
def init_weights_xavier(m):
    if type(m) == BatchLinear or type(m) == nn.Linear:
        if hasattr(m, 'weight'):
            nn.init.xavier_normal_(m.weight)
 
 
def sine_init(m):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            # See supplement Sec. 1.5 for discussion of factor 30
            m.weight.uniform_(-np.sqrt(6 / num_input) / 30, np.sqrt(6 / num_input) / 30)
 
 
def last_layer_linear_init(m):
    offset = torch.tensor(-3.0)
    with torch.no_grad():
        if hasattr(m, 'bias'):
            # m.bias = m.bias + offset
            m.bias.add(offset)
 
 
 
def first_layer_sine_init(m):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            # See paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for discussion of factor 30
            m.weight.uniform_(-1 / num_input, 1 / num_input)
            # m.weight.uniform_(-np.pi, np.pi)
 
 
###################
# Complex operators
def compl_conj(x):
    y = x.clone()
    y[..., 1::2] = -1 * y[..., 1::2]
    return y
 
 
def compl_div(x, y):
    ''' x / y '''
    a = x[..., ::2]
    b = x[..., 1::2]
    c = y[..., ::2]
    d = y[..., 1::2]
 
    outr = (a * c + b * d) / (c ** 2 + d ** 2)
    outi = (b * c - a * d) / (c ** 2 + d ** 2)
    out = torch.zeros_like(x)
    out[..., ::2] = outr
    out[..., 1::2] = outi
    return out
 
 
def compl_mul(x, y):
    '''  x * y '''
    a = x[..., ::2]
    b = x[..., 1::2]
    c = y[..., ::2]
    d = y[..., 1::2]
 
    outr = a * c - b * d
    outi = (a + b) * (c + d) - a * c - b * d
    out = torch.zeros_like(x)
    out[..., ::2] = outr
    out[..., 1::2] = outi
    return out