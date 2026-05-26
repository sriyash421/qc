import functools
from typing import Any, Callable, Optional, Sequence

import flax.linen as nn
import jax
import jax.image
import jax.numpy as jnp

from utils.networks import MLP


class ResnetStack(nn.Module):
    """ResNet stack module."""

    num_features: int
    num_blocks: int
    max_pooling: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        conv_out = nn.Conv(
            features=self.num_features,
            kernel_size=(3, 3),
            strides=1,
            kernel_init=initializer,
            padding='SAME',
        )(x)

        if self.max_pooling:
            conv_out = nn.max_pool(
                conv_out,
                window_shape=(3, 3),
                padding='SAME',
                strides=(2, 2),
            )

        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)

            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)
            conv_out += block_input

        return conv_out


class ImpalaEncoder(nn.Module):
    """IMPALA encoder."""

    width: int = 1
    stack_sizes: tuple = (16, 32, 32)
    num_blocks: int = 2
    dropout_rate: float = None
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    def setup(self):
        stack_sizes = self.stack_sizes
        self.stack_blocks = [
            ResnetStack(
                num_features=stack_sizes[i] * self.width,
                num_blocks=self.num_blocks,
            )
            for i in range(len(stack_sizes))
        ]
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(rate=self.dropout_rate)

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        x = x.astype(jnp.float32) / 255.0

        conv_out = x

        for idx in range(len(self.stack_blocks)):
            conv_out = self.stack_blocks[idx](conv_out)
            if self.dropout_rate is not None:
                conv_out = self.dropout(conv_out, deterministic=not train)

        conv_out = nn.relu(conv_out)
        if self.layer_norm:
            conv_out = nn.LayerNorm()(conv_out)
        out = conv_out.reshape((*x.shape[:-3], -1))

        out = MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)

        return out


class MyGroupNorm(nn.GroupNorm):
    def __call__(self, x):
        if x.ndim == 3:
            x = x[jnp.newaxis]
            x = super().__call__(x)
            return x[0]
        return super().__call__(x)


class ResNetBlock(nn.Module):
    filters: int
    conv: Any
    norm: Any
    act: Callable
    strides: tuple = (1, 1)

    @nn.compact
    def __call__(self, x):
        residual = x
        y = self.conv(self.filters, (3, 3), self.strides)(x)
        y = self.norm()(y)
        y = self.act(y)
        y = self.conv(self.filters, (3, 3))(y)
        y = self.norm()(y)

        if residual.shape != y.shape:
            residual = self.conv(self.filters, (1, 1), self.strides, name='conv_proj')(residual)
            residual = self.norm(name='norm_proj')(residual)

        return self.act(residual + y)


class ResNetEncoder(nn.Module):
    stage_sizes: Sequence[int] = (1, 1, 1, 1)
    num_filters: int = 64
    pooling_method: str = 'avg'
    bottleneck_dim: Optional[int] = None
    image_size: tuple = (128, 128)

    @nn.compact
    def __call__(self, observations, train=True, cond_var=None):
        del train, cond_var
        if observations.shape[-3:-1] != self.image_size:
            observations = jax.image.resize(
                observations,
                (*observations.shape[:-3], *self.image_size, observations.shape[-1]),
                method='bilinear',
            )

        mean = jnp.array([0.485, 0.456, 0.406])
        std = jnp.array([0.229, 0.224, 0.225])
        x = (observations.astype(jnp.float32) / 255.0 - mean) / std

        conv = functools.partial(
            nn.Conv,
            use_bias=False,
            kernel_init=nn.initializers.kaiming_normal(),
        )
        norm = functools.partial(MyGroupNorm, num_groups=4, epsilon=1e-5)
        act = nn.relu

        x = conv(
            self.num_filters,
            (7, 7),
            (2, 2),
            padding=[(3, 3), (3, 3)],
            name='conv_init',
        )(x)
        x = norm(name='norm_init')(x)
        x = act(x)
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding='SAME')

        for i, block_size in enumerate(self.stage_sizes):
            for j in range(block_size):
                stride = (2, 2) if i > 0 and j == 0 else (1, 1)
                x = ResNetBlock(
                    self.num_filters * 2**i,
                    strides=stride,
                    conv=conv,
                    norm=norm,
                    act=act,
                )(x)

        if self.pooling_method == 'avg':
            x = jnp.mean(x, axis=(-3, -2))
        elif self.pooling_method == 'max':
            x = jnp.max(x, axis=(-3, -2))
        elif self.pooling_method == 'none':
            x = x.reshape((*x.shape[:-3], -1))
        else:
            raise ValueError(f'Unknown pooling method: {self.pooling_method}')

        if self.bottleneck_dim is not None:
            x = nn.Dense(self.bottleneck_dim)(x)
            x = nn.LayerNorm()(x)
            x = nn.tanh(x)

        return x


class PreTrainedResNet10Encoder(nn.Module):
    num_views: int = 3
    bottleneck_dim: int = 512
    freeze_backbone: bool = False

    @nn.compact
    def __call__(self, observations, train=True, cond_var=None):
        del cond_var
        if observations.shape[-1] % 3 != 0:
            raise ValueError(f'Expected concatenated RGB observations, got {observations.shape[-1]} channels.')

        num_views = min(self.num_views, observations.shape[-1] // 3)
        pretrained_encoder = ResNetEncoder(stage_sizes=(1, 1, 1, 1), bottleneck_dim=None, name='pretrained_encoder')
        embeddings = []
        for view_idx in range(num_views):
            image = observations[..., view_idx * 3 : (view_idx + 1) * 3]
            embedding = pretrained_encoder(image, train=train)
            if self.freeze_backbone:
                embedding = jax.lax.stop_gradient(embedding)
            embeddings.append(embedding)
        x = jnp.concatenate(embeddings, axis=-1)
        x = MLP((self.bottleneck_dim,), activate_final=True)(x)
        return x


encoder_modules = {
    'impala': ImpalaEncoder,
    'impala_debug': functools.partial(ImpalaEncoder, num_blocks=1, stack_sizes=(4, 4)),
    'impala_small': functools.partial(ImpalaEncoder, num_blocks=1),
    'impala_large': functools.partial(ImpalaEncoder, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)),
    'resnet10_pretrained': PreTrainedResNet10Encoder,
}
