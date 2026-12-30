"""Synthetic poses and an in-memory velocity channel only."""
from time import monotonic
from unittest import TestCase
import numpy as np
from vision_follow_me import pipeline as vision
from motion_follow_me.mozi import motion
from tests.test_follow_session import make_output
from motion_follow_me.tests.test_neutral import status
from motion_follow_me.controller.gaits import registry,velocity_free

class Gestures(TestCase):
    def setUp(self):
        self.g = vision.WaveGate.__new__(vision.WaveGate)
        self.g.previous, self.g.stamp = [], None
        self.g.window,self.g.max_gap = 6.,1.5
        self.g.span = vision.argument_parser('test').get_default('wave_span')

    def hand(self,x,shift=0,confidence=.95):
        k=np.zeros((17,3))
        k[5],k[6]=[150+shift,200,.9],[250+shift,200,.9]
        k[7],k[9]=[160+shift,178,.9],[x+shift,100,confidence]
        return ([45+shift,44,360+shift,570],.94,k)

    def wave(self,xs,*,both=False,conf=.95,dt=.25):
        for n,x in enumerate(xs):
            found=[self.hand(x,confidence=conf)]
            if both:found.append(self.hand(x,500))
            _,event=self.g.select(found, n*dt)
        return event

    def test_one_round_trip(self):
        self.assertEqual(self.wave([160,186,160]),'wave-selected')
        self.assertEqual(self.g.debug['wave_required'],1)
        self.assertEqual(self.g.debug['wave_swings'],1)

    def test_small_jitter_not_wave(self):
        self.assertEqual(self.wave([160,171,161,170,162]),'wave-wait')

    def test_one_way_is_enough(self):
        self.assertEqual(self.wave([160,175,190]),'wave-selected')
        self.assertEqual(self.wave([190,160],dt=.4),'wave-selected')
        self.assertEqual(self.wave([160,190],dt=.1),'wave-wait')
        self.assertEqual(self.g.debug['wave_swings'],0)
        self.assertEqual(self.wave([160,190],dt=.4),'wave-selected')
        self.assertEqual(self.g.debug['wave_swings'],1)

    def test_two_wavers_conflict(self):
        self.assertEqual(self.wave([150,185,150],both=True),'wave-ambiguous')

    def test_low_confidence_and_gap(self):
        self.assertEqual(self.wave([160,190,160],conf=.32),'wave-wait')
        self.assertEqual(self.wave([160,190,160],dt=1.6),'wave-wait')

class Handoff(TestCase):
    def test_neutral_idle_requires_board_support(self):
        s=status(input_fresh=True,requested_velocity=motion.ZERO)
        self.assertFalse(velocity_free(s))
        s['velocity_owner']='idle_zero'
        self.assertTrue(velocity_free(s))
        self.assertEqual(motion.start_blocker(s),'')
        self.assertFalse(velocity_free(dict(s,mode='walk')))
        self.assertFalse(velocity_free(dict(s,requested_velocity=dict(motion.ZERO,vx=.2))))
        self.assertTrue(motion.start_blocker(dict(s,joint_test={'id':1})))

    def test_owner_is_not_part_of_the_velocity(self):
        o=make_output()
        session=o.session
        session.standby=True
        state=status(input_fresh=True,requested_velocity=motion.ZERO,velocity_owner='idle_zero',policies=[])
        writes=[]
        def request(endpoint, body=None):
            if endpoint=='status':return state
            writes.append((endpoint,body))
            if endpoint=='mode':
                state.update(mode=body['mode'],velocity_owner='follow' if body['mode']=='walk' else 'idle',input_fresh=False)
            else:
                state.update(requested_velocity={k:body[k] for k in motion.ZERO},input_fresh=bool(body['vx']))
        monitor=motion.StatusMonitor(session, request)
        loop=motion.MotionLoop(o,request,monitor)
        def tick(frame,run=True):
            box=(400,300,600,700)
            o.accept(dict(frame=frame,state='tracking',target_id=1,valid=True,
                    processing_ms=2,read_mono_s=monotonic()),box,box,(1000,1000),None)
            o.tick()
            now=monotonic()
            session.observe(state,now,now,registry([]),motion.start_blocker(state))
            monitor.latest=now,dict(state),registry([])
            if run:loop.cycle(monotonic())
        tick(1,False)
        self.assertTrue(session.snapshot()['can_start'])
        session.change('start','default')
        for n in range(2,10):tick(n)
        self.assertEqual(writes[0][1]['mode'],'walk')
        self.assertTrue(any(b.get('vx',0)>0 for _,b in writes))
        self.assertNotIn('follow_id',session.snapshot()['sent'])
        session.change('stop')
        tick(10)
        self.assertEqual(writes[-1][1]['mode'],'neutral')
        self.assertEqual(len({b['follow_id'] for _,b in writes}),1)
        self.assertFalse(session.snapshot()['running'])
