/// A position in a deterministic game. Two consecutive actions may belong
/// to the same player. The game decides when control changes hands.
pub trait Game: Sized {
    type Player: Copy + Eq;
    type Action: Copy + Eq;

    fn to_move(&self) -> Self::Player;
    fn legal_actions(&self) -> impl Iterator<Item = Self::Action>;

    /// Return the successor, or `None` for an illegal action.
    fn after(&self, action: Self::Action) -> Option<Self>;
}
