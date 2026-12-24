import unittest
import torch
from ada_nr.temporal import History, sample, truncate_half


class Temporal(unittest.TestCase):
    def setUp(self):
        self.y,self.x = torch.meshgrid(torch.arange(24),torch.arange(32),indexing="ij")
        self.rgb = torch.stack([self.x/32,self.y/24,torch.ones_like(self.y)*.2])[None]

    def test_identity(self):
        xy = torch.stack([self.x,self.y],-1).float()
        torch.testing.assert_close(sample(self.rgb,xy), self.rgb)

    def test_translation(self):
        next_scene = self.rgb.roll(1,-1)
        motion = torch.zeros(24,32,2)
        motion[...,0] = -1.
        prior,_,trust = History(self.rgb,self.rgb).warp(next_scene,motion)
        torch.testing.assert_close(next_scene,prior)
        self.assertFalse(trust[...,0].any())
        self.assertTrue(trust[...,1:].all())

    def test_occlusion(self):
        motion = torch.zeros(24,32,2)
        for scene,conf in [(self.rgb,torch.zeros(24,32)), (self.rgb+.2,None)]:
            prior,_,trust = History(self.rgb*.5,self.rgb).warp(scene,motion,conf)
            torch.testing.assert_close(scene,prior)
            self.assertFalse(trust.any())

    def test_fp16_history(self):
        values = torch.linspace(0.,1.,32907)
        stored = truncate_half(values)
        self.assertTrue((stored<=values).all())
        self.assertTrue(((values-stored)<1/2048).all())
        torch.testing.assert_close(stored,stored.half().float(),rtol=0,atol=0)
