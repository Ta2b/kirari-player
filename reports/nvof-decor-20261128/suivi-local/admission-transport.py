"""Modèle CPU de contrat temporel d'un futur calque, pas le runtime.

Le résultat exact à une échéance de paire est immuable pour ses instants.
L'échec d'une preuve active impose RIFE et l'interdit jusqu'à une transition
physique/phase sûre confirmée (ou un nouveau plan). Aucune carte voisine ne
peut remplacer la preuve courante. Les temps ici sont un oracle de test.
"""
from dataclasses import dataclass
from enum import Enum
import unittest


class Mode(Enum):
    RIFE='RIFE'
    ACTIVE='G'
    LOCKED='RIFE-latched'


@dataclass(frozen=True)
class Pair:
    epoch:int
    left:int
    right:int
    now_us:int        # dernière décision possible avant lancement des travaux de paire
    first_deadline_us:int
    reserve_us:int    # réserve restant nécessaire au warp/présentation, mesurée ensuite
    cut:bool=False


@dataclass(frozen=True)
class Proof:
    epoch:int
    left:int
    right:int
    plan:int
    ready_us:int
    certified:bool    # géométrie + visibilité propre aux deux sources courantes
    safe_transition:bool=False # oracle d'un raccord G/RIFE physiquement/phase sûr


@dataclass(frozen=True)
class Decision:
    render:str
    plan:int|None
    reason:str
    wait_us:int
    mode:Mode


class Admission:
    def __init__(self,max_wait_us=0):
        if max_wait_us<0:raise ValueError('attente négative')
        self.max_wait_us=max_wait_us;self.reset()

    def reset(self):
        self.mode=Mode.RIFE;self.plan=None;self.streak=0;self.previous=None;self.last_decision=None

    def remember(self,decision):
        self.last_decision=decision;return decision

    def decide(self,pair,proof):
        # Pas une mesure/relecture à chaque sous-instant : un seul choix par paire.
        if self.previous is not None and (self.previous.epoch,self.previous.left,self.previous.right)==(pair.epoch,pair.left,pair.right):
            return self.last_decision
        if pair.cut or (self.previous is not None and
            (self.previous.epoch!=pair.epoch or self.previous.right!=pair.left)):
            self.reset()
        self.previous=pair
        if pair.cut:
            return self.remember(Decision('RIFE',None,'coupe',0,self.mode))
        # Le budget est borné par le temps source réel restant, indépendamment du taux d'affichage.
        # Ne jamais emprunter la réserve du warp/présentation, ni une somme négative.
        slack=max(0,pair.first_deadline_us-pair.now_us-pair.reserve_us)
        bound=min(self.max_wait_us,slack)
        exact=proof is not None and (proof.epoch,proof.left,proof.right)==(pair.epoch,pair.left,pair.right)
        wait=0 if not exact else min(bound,max(0,proof.ready_us-pair.now_us))
        ready=bool(exact and pair.now_us+pair.reserve_us<=pair.first_deadline_us and
                   proof.ready_us<=pair.now_us+bound and proof.certified)
        if not ready:
            self.streak=0
            if self.mode==Mode.ACTIVE:self.mode=Mode.LOCKED
            self.plan=None
            return self.remember(Decision('RIFE',None,'preuve absente/tardive/invalide',wait,self.mode))
        same=proof.plan==self.plan
        if self.mode==Mode.ACTIVE and not same:
            # Une autre affine qualifiée n'est pas la même matière. Ne pas changer d'identité en cours.
            self.mode=Mode.LOCKED;self.plan=proof.plan;self.streak=1
            return self.remember(Decision('RIFE',None,'identité changée',wait,self.mode))
        self.streak=self.streak+1 if same else 1;self.plan=proof.plan
        if self.mode==Mode.ACTIVE:
            return self.remember(Decision('G',proof.plan,'preuve exacte et même identité',wait,self.mode))
        # Au moins deux paires consécutives (trois sources), comme la porte de consensus. La réadmission
        # dans le même plan après un échec n'est permise que par une transition explicitement sûre.
        if self.streak>=2 and proof.safe_transition:
            self.mode=Mode.ACTIVE
            return self.remember(Decision('G',proof.plan,'admission sur transition sûre',wait,self.mode))
        return self.remember(Decision('RIFE',None,'apprentissage ou verrou jusqu’au raccord sûr',wait,self.mode))


def fixture(i,ready=0,plan=9,safe=False,epoch=1,certified=True):
    # 24 Hz source, ~6ms pour les instants ×7. Ici la réserve et la borne sont des valeurs
    # arbitraires d'oracle de test, PAS un choix de performance pour Kirari.
    now=i*41667
    return Pair(epoch,i,i+1,now,now+2000,1500),Proof(epoch,i,i+1,plan,now+ready,certified,safe)


class Checks(unittest.TestCase):
    def test_schedule_before_deadline_invariant(self):
        routes=[]
        for ready in (0,300):
            stage=Admission(500);out=[]
            for i in range(5):
                p,v=fixture(i,ready,safe=i==1);out.append(stage.decide(p,v).render)
            routes.append(out)
        self.assertEqual(routes,[['RIFE','G','G','G','G']]*2)

    def test_one_miss_cannot_produce_pairwise_oscillation(self):
        stage=Admission(500);out=[]
        for i,ready in enumerate((0,0,700,0,700,0,0)):
            p,v=fixture(i,ready,safe=i==1);out.append(stage.decide(p,v).render)
        self.assertEqual(out,['RIFE','G','RIFE','RIFE','RIFE','RIFE','RIFE'])
        self.assertEqual(stage.mode,Mode.LOCKED)

    def test_readmit_needs_exact_current_transition_not_just_many_ready(self):
        stage=Admission(500)
        for i in (0,1,2):
            p,v=fixture(i,700 if i==2 else 0,safe=i==1);stage.decide(p,v)
        p,v=fixture(3,0,safe=True);self.assertEqual(stage.decide(p,v).render,'RIFE')
        p,v=fixture(4,0,safe=False);self.assertEqual(stage.decide(p,v).render,'RIFE')
        p,v=fixture(5,0,safe=True);self.assertEqual(stage.decide(p,v).render,'G')

    def test_no_borrow_or_wait_on_wrong_epoch_or_pair(self):
        stage=Admission(500)
        p,v=fixture(0);self.assertEqual(stage.decide(p,v).render,'RIFE')
        p,v=fixture(1,0,safe=True);self.assertEqual(stage.decide(p,v).render,'G')
        q,_=fixture(2);got=stage.decide(q,v)
        self.assertEqual((got.render,got.wait_us,got.mode),('RIFE',0,Mode.LOCKED))
        q,v=fixture(3,epoch=2,safe=True);self.assertEqual(stage.decide(q,v).render,'RIFE')
        self.assertEqual(stage.mode,Mode.RIFE)

    def test_cut_and_new_identity_reset_material_not_just_motion(self):
        stage=Admission(500)
        for i in (0,1):
            p,v=fixture(i,safe=i==1);stage.decide(p,v)
        p,v=fixture(2,plan=10,safe=True);self.assertEqual(stage.decide(p,v).render,'RIFE')
        self.assertEqual(stage.mode,Mode.LOCKED)
        p,v=fixture(3,plan=10,safe=True);self.assertEqual(stage.decide(p,v).render,'G')
        p,v=fixture(4,plan=10,safe=True);p=Pair(p.epoch,p.left,p.right,p.now_us,p.first_deadline_us,p.reserve_us,cut=True)
        self.assertEqual(stage.decide(p,v).render,'RIFE');self.assertIsNone(stage.plan)

    def test_wait_never_spends_presentation_reserve(self):
        stage=Admission(1000)
        p,v=fixture(0,ready=450);got=stage.decide(p,v);self.assertEqual(got.wait_us,450)
        p,v=fixture(1,ready=800,safe=True);got=stage.decide(p,v);self.assertEqual(got.wait_us,500);self.assertEqual(got.render,'RIFE')
        p,v=fixture(2,ready=100,safe=True);p=Pair(p.epoch,p.left,p.right,p.now_us,p.now_us+500,1000)
        got=stage.decide(p,v);self.assertEqual((got.wait_us,got.render),(0,'RIFE'))

    def test_late_map_cannot_change_an_already_announced_pair(self):
        stage=Admission(500)
        p,v=fixture(0);stage.decide(p,v)
        p,v=fixture(1,ready=800,safe=True);chosen=stage.decide(p,v);self.assertEqual(chosen.render,'RIFE')
        # Une carte devenue prête ou une relecture lors des autres fractions t ne change rien.
        _,ready=fixture(1,ready=0,safe=True)
        for _ in range(6):self.assertEqual(stage.decide(p,ready),chosen)


if __name__=='__main__':unittest.main()
